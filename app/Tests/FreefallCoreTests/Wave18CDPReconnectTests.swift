import XCTest
@testable import FreefallCore

final class Wave18CDPReconnectTests: XCTestCase {
    func testClassifyDisconnectCauses() {
        XCTAssertEqual(CDPReconnectController.classifyDisconnect("Inspector.targetCrashed"), .targetCrashed)
        XCTAssertEqual(CDPReconnectController.classifyDisconnect("Target.targetDestroyed"), .targetCrashed)
        XCTAssertEqual(CDPReconnectController.classifyDisconnect("Execution context was destroyed"), .navigation)
        XCTAssertEqual(CDPReconnectController.classifyDisconnect("frame was detached"), .navigation)
        XCTAssertEqual(CDPReconnectController.classifyDisconnect("CDP read timed out"), .timeout)
        XCTAssertEqual(CDPReconnectController.classifyDisconnect("WebSocket EOF"), .socketClosed)
    }

    func testLoopbackWebSocketGuardRejectsRemoteHosts() {
        XCTAssertTrue(CDPReconnectController.isLoopbackWebSocket("ws://127.0.0.1:9222/devtools/page/1"))
        XCTAssertTrue(CDPReconnectController.isLoopbackWebSocket("ws://localhost:9223/devtools/page/2"))
        XCTAssertTrue(CDPReconnectController.isLoopbackWebSocket("ws://[::1]:9333/devtools/page/3"))
        XCTAssertFalse(CDPReconnectController.isLoopbackWebSocket("ws://evil.example:9222/devtools/page/1"))
        XCTAssertFalse(CDPReconnectController.isLoopbackWebSocket("wss://127.0.0.1:9222/devtools/page/1"))
        XCTAssertFalse(CDPReconnectController.isLoopbackWebSocket("http://127.0.0.1:9222/json/list"))
    }

    func testPolicyBoundedBackoffWithJitter() {
        let policy = CDPReconnectPolicy(baseDelayMs: 50, maxDelayMs: 400, maxRetries: 6, jitterRatio: 0.2)
        for attempt in 1...10 {
            let low = policy.delayMs(attempt: attempt, unitRandom: 0.0)
            let high = policy.delayMs(attempt: attempt, unitRandom: 1.0)
            XCTAssertGreaterThanOrEqual(low, 0.0)
            XCTAssertLessThanOrEqual(low, high)
            XCTAssertLessThanOrEqual(high, 400.0)
        }
        XCTAssertEqual(policy.delayMs(attempt: 1, unitRandom: 0.5), 50.0, accuracy: 0.01)
        XCTAssertEqual(policy.delayMs(attempt: 10, unitRandom: 0.5), 400.0, accuracy: 0.01)
    }

    func testIdempotentReconnectAndCrashURLFallbackZeroLeak() {
        let policy = CDPReconnectPolicy(baseDelayMs: 10, maxDelayMs: 80, maxRetries: 3, jitterRatio: 0.0)
        let ctrl = CDPReconnectController(policy: policy)

        let orig = CDPTargetDescriptor(
            targetID: "tab-1",
            url: "https://app.local/orders",
            title: "Orders",
            wsURL: "ws://127.0.0.1:9222/devtools/page/tab-1"
        )
        ctrl.remember(target: orig)

        // Idempotent non-forced call while connected coalesces without opening a new socket.
        var attachCount = 0
        var openSockets = 1
        var maxSockets = 1

        let coalesced = ctrl.reconnect(
            reason: .socketClosed,
            force: false,
            closeCurrent: { openSockets = max(0, openSockets - 1) },
            listTargets: { [orig] },
            attach: { _ in attachCount += 1; openSockets += 1; return true }
        )
        XCTAssertEqual(coalesced?.targetID, "tab-1")
        XCTAssertEqual(attachCount, 0)
        XCTAssertEqual(ctrl.snapshot.coalescedCalls, 1)
        XCTAssertEqual(openSockets, 1)

        // Forced reconnect after renderer crash replaces targetID -> falls back to URL match
        // and ignores non-loopback targets.
        let remoteEvil = CDPTargetDescriptor(
            targetID: "tab-1",
            url: "https://app.local/orders",
            title: "Orders",
            wsURL: "ws://evil.example:9222/devtools/page/tab-1"
        )
        let reborn = CDPTargetDescriptor(
            targetID: "tab-2",
            url: "https://app.local/orders",
            title: "Orders",
            wsURL: "ws://127.0.0.1:9222/devtools/page/tab-2"
        )
        var waits: [Double] = []
        var failOnce = true
        let attached = ctrl.reconnect(
            reason: .targetCrashed,
            force: true,
            closeCurrent: { openSockets = max(0, openSockets - 1) },
            listTargets: { [remoteEvil, reborn] },
            attach: { _ in
                attachCount += 1
                if failOnce {
                    failOnce = false
                    return false
                }
                openSockets += 1
                maxSockets = max(maxSockets, openSockets)
                return true
            },
            waitMs: { waits.append($0) }
        )

        XCTAssertEqual(attached?.targetID, "tab-2")
        XCTAssertEqual(waits, [10.0])
        XCTAssertEqual(ctrl.snapshot.attachedTargetID, "tab-2")
        XCTAssertEqual(ctrl.snapshot.lastDisconnect, .targetCrashed)
        XCTAssertEqual(ctrl.snapshot.reconnectSuccesses, 1)
        XCTAssertEqual(ctrl.snapshot.activeConnections, 1)
        XCTAssertEqual(maxSockets, 1)

        // 100-step reconnect soak: zero leaked sockets.
        for step in 0..<100 {
            let nextTab = CDPTargetDescriptor(
                targetID: "soak-\(step)",
                url: "https://app.local/orders",
                title: "Orders",
                wsURL: "ws://127.0.0.1:9222/devtools/page/soak-\(step)"
            )
            let ok = ctrl.reconnect(
                reason: step % 2 == 0 ? .navigation : .targetCrashed,
                force: true,
                closeCurrent: { openSockets = max(0, openSockets - 1) },
                listTargets: { [nextTab] },
                attach: { _ in
                    openSockets += 1
                    maxSockets = max(maxSockets, openSockets)
                    return true
                }
            )
            XCTAssertEqual(ok?.targetID, "soak-\(step)")
            XCTAssertEqual(openSockets, 1)
        }

        ctrl.disconnect(closeCurrent: { openSockets = max(0, openSockets - 1) })
        XCTAssertEqual(openSockets, 0)
        XCTAssertEqual(maxSockets, 1)
        XCTAssertEqual(ctrl.snapshot.activeConnections, 0)
        XCTAssertFalse(ctrl.snapshot.connected)
    }
}
