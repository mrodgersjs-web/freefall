import Foundation

/// Cause of a CDP WebSocket disconnect triggering self-healing reconnect.
public enum CDPDisconnectKind: String, Equatable, Sendable {
    case navigation
    case targetCrashed
    case socketClosed
    case timeout
}

/// Bounded exponential retry backoff policy with deterministic jitter support.
public struct CDPReconnectPolicy: Equatable, Sendable {
    public let baseDelayMs: Double
    public let maxDelayMs: Double
    public let maxRetries: Int
    public let jitterRatio: Double

    public init(baseDelayMs: Double = 50.0, maxDelayMs: Double = 2000.0, maxRetries: Int = 5, jitterRatio: Double = 0.2) {
        self.baseDelayMs = max(1.0, baseDelayMs)
        self.maxDelayMs = max(self.baseDelayMs, maxDelayMs)
        self.maxRetries = max(1, maxRetries)
        self.jitterRatio = min(0.5, max(0.0, jitterRatio))
    }

    /// Bounded delay in milliseconds for 1-based `attempt`. `unitRandom` in [0, 1].
    public func delayMs(attempt: Int, unitRandom: Double = 0.5) -> Double {
        let exponent = Double(max(0, attempt - 1))
        let capped = min(maxDelayMs, baseDelayMs * pow(2.0, exponent))
        let u = min(1.0, max(0.0, unitRandom))
        let jitter = (u * 2.0 - 1.0) * jitterRatio * capped
        return min(maxDelayMs, max(0.0, capped + jitter))
    }
}

/// Lightweight loopback CDP page target descriptor.
public struct CDPTargetDescriptor: Equatable, Sendable {
    public let targetID: String
    public let url: String
    public let title: String
    public let wsURL: String

    public init(targetID: String, url: String, title: String = "", wsURL: String) {
        self.targetID = targetID
        self.url = url
        self.title = title
        self.wsURL = wsURL
    }
}

/// Observable snapshot of `CDPReconnectController` state.
public struct CDPReconnectSnapshot: Equatable, Sendable {
    public let connected: Bool
    public let attachedTargetID: String?
    public let attachedURL: String?
    public let generation: Int
    public let activeConnections: Int
    public let reconnectAttempts: Int
    public let reconnectSuccesses: Int
    public let coalescedCalls: Int
    public let lastDisconnect: CDPDisconnectKind?
}

/// Idempotent CDP WebSocket reconnect and target/tab re-attachment controller.
/// Guarantees zero duplicate sockets on concurrent reconnects and exact/URL fallback re-attachment.
public final class CDPReconnectController: @unchecked Sendable {
    public let policy: CDPReconnectPolicy
    private let lock = NSLock()
    private var connectedValue = false
    private var inFlight = false
    private var generationValue = 0
    private var activeConnectionsValue = 0
    private var attachedTargetIDValue: String?
    private var attachedURLValue: String?
    private var attachedTitleValue: String?
    private var reconnectAttemptsValue = 0
    private var reconnectSuccessesValue = 0
    private var coalescedCallsValue = 0
    private var lastDisconnectValue: CDPDisconnectKind?

    public init(policy: CDPReconnectPolicy = CDPReconnectPolicy()) {
        self.policy = policy
    }

    /// Classify a CDP error/close message into navigation, target crash, timeout, or socket close.
    public static func classifyDisconnect(_ message: String) -> CDPDisconnectKind {
        let low = message.lowercased()
        if low.contains("crashed") || low.contains("targetdestroyed") || low.contains("target closed") {
            return .targetCrashed
        }
        if low.contains("navigat") || low.contains("context was destroyed") || low.contains("frame was detached") {
            return .navigation
        }
        if low.contains("timeout") || low.contains("timed out") {
            return .timeout
        }
        return .socketClosed
    }

    /// Validate that a discovered CDP target WebSocket URL is strictly loopback.
    public static func isLoopbackWebSocket(_ wsURL: String) -> Bool {
        guard let comps = URLComponents(string: wsURL),
              let scheme = comps.scheme?.lowercased(), scheme == "ws",
              let host = comps.host?.lowercased()
        else { return false }
        let clean = host.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        return clean == "127.0.0.1" || clean == "localhost" || clean == "::1"
    }

    /// Remember the currently attached tab for future navigation/crash re-attachment.
    public func remember(target: CDPTargetDescriptor) {
        lock.lock()
        attachedTargetIDValue = target.targetID
        attachedURLValue = target.url
        attachedTitleValue = target.title
        connectedValue = true
        activeConnectionsValue = 1
        lock.unlock()
    }

    /// Idempotent reconnect with bounded retries, closing prior socket before attaching a new one.
    @discardableResult
    public func reconnect(
        reason: CDPDisconnectKind,
        force: Bool = false,
        closeCurrent: () -> Void = {},
        listTargets: () -> [CDPTargetDescriptor],
        attach: (CDPTargetDescriptor) -> Bool,
        waitMs: (Double) -> Void = { _ in }
    ) -> CDPTargetDescriptor? {
        lock.lock()
        if !force && (inFlight || connectedValue), let currentID = attachedTargetIDValue, let currentURL = attachedURLValue {
            coalescedCallsValue += 1
            let existing = CDPTargetDescriptor(targetID: currentID, url: currentURL, title: attachedTitleValue ?? "", wsURL: "ws://127.0.0.1")
            lock.unlock()
            return existing
        }
        inFlight = true
        lastDisconnectValue = reason
        let wantedID = attachedTargetIDValue
        let wantedURL = attachedURLValue
        let wantedTitle = attachedTitleValue
        lock.unlock()

        defer {
            lock.lock()
            inFlight = false
            lock.unlock()
        }

        for attempt in 1...policy.maxRetries {
            // Always close previous socket before re-attaching (zero socket leak).
            closeCurrent()
            lock.lock()
            connectedValue = false
            activeConnectionsValue = 0
            reconnectAttemptsValue += 1
            lock.unlock()

            let targets = listTargets().filter { Self.isLoopbackWebSocket($0.wsURL) }
            if let chosen = pickTarget(from: targets, wantedID: wantedID, wantedURL: wantedURL, wantedTitle: wantedTitle),
               attach(chosen) {
                lock.lock()
                attachedTargetIDValue = chosen.targetID
                attachedURLValue = chosen.url
                attachedTitleValue = chosen.title
                connectedValue = true
                activeConnectionsValue = 1
                generationValue += 1
                reconnectSuccessesValue += 1
                lock.unlock()
                return chosen
            }

            if attempt < policy.maxRetries {
                let delay = policy.delayMs(attempt: attempt)
                if delay > 0 { waitMs(delay) }
            }
        }
        return nil
    }

    public func disconnect(closeCurrent: () -> Void = {}) {
        closeCurrent()
        lock.lock()
        connectedValue = false
        activeConnectionsValue = 0
        lock.unlock()
    }

    public var snapshot: CDPReconnectSnapshot {
        lock.withLock {
            CDPReconnectSnapshot(
                connected: connectedValue,
                attachedTargetID: attachedTargetIDValue,
                attachedURL: attachedURLValue,
                generation: generationValue,
                activeConnections: activeConnectionsValue,
                reconnectAttempts: reconnectAttemptsValue,
                reconnectSuccesses: reconnectSuccessesValue,
                coalescedCalls: coalescedCallsValue,
                lastDisconnect: lastDisconnectValue
            )
        }
    }

    private func pickTarget(
        from targets: [CDPTargetDescriptor],
        wantedID: String?,
        wantedURL: String?,
        wantedTitle: String?
    ) -> CDPTargetDescriptor? {
        if let wantedID, let exact = targets.first(where: { $0.targetID == wantedID }) {
            return exact
        }
        if let wantedURL, !wantedURL.isEmpty, let byURL = targets.first(where: { $0.url == wantedURL }) {
            return byURL
        }
        if let wantedTitle, !wantedTitle.isEmpty, let byTitle = targets.first(where: { $0.title == wantedTitle }) {
            return byTitle
        }
        return targets.first
    }
}
