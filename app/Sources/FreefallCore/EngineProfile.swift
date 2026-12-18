import Foundation

/// One-click engine and cascade presets for Freefall's macOS cockpit (#1902, #2067).
/// Pure Foundation so FreefallCore, FreefallApp, and unit tests share one contract.
public enum EngineProfile: String, CaseIterable, Identifiable, Equatable, Sendable {
    case googleLiveDuplexJev = "google_live_duplex_jev"
    case rigLocalUltraFast = "rig_local_ultra_fast"
    case hybridAuto = "hybrid_auto"
    case customOpenAICompatible = "custom_openai_compatible"

    public var id: String { rawValue }

    /// Exact label shown in Settings > Models and the cockpit HUD.
    public var title: String {
        switch self {
        case .googleLiveDuplexJev: return "Google Live Duplex + JEV"
        case .rigLocalUltraFast: return "RIG Local Ultra-Fast"
        case .hybridAuto: return "Hybrid Auto"
        case .customOpenAICompatible: return "Custom OpenAI-Compatible Endpoint"
        }
    }

    /// Short description of the voice + decision cascade wired by this profile.
    public var subtitle: String {
        switch self {
        case .googleLiveDuplexJev:
            return "Gemini Live Duplex voice + Google JEV / Gemini Decision-2 cascade"
        case .rigLocalUltraFast:
            return "Local/LAN Blackwell planner + RIG Edge decider + on-Mac voice"
        case .hybridAuto:
            return "Adaptive Google Live Duplex + JEV with local Blackwell fallback"
        case .customOpenAICompatible:
            return "Bring your own base URL, model, and API wire format"
        }
    }

    /// Compact voice + decision label rendered in the HUD/popover status bar.
    public var engineBadgeName: String {
        switch self {
        case .googleLiveDuplexJev: return "Google Live Duplex + JEV"
        case .rigLocalUltraFast: return "RIG Local Ultra-Fast · Blackwell"
        case .hybridAuto: return "Hybrid Auto · Duplex + RIG"
        case .customOpenAICompatible: return "Custom OpenAI-Compatible"
        }
    }

    /// Wire format for a custom endpoint (#2067).
    public enum CustomEndpointFormat: String, CaseIterable, Identifiable, Equatable, Sendable {
        case openAIChat = "openai-chat"
        case openAIResponses = "openai-responses"
        case anthropic = "anthropic"

        public var id: String { rawValue }

        public var title: String {
            switch self {
            case .openAIChat: return "OpenAI Chat Completions"
            case .openAIResponses: return "OpenAI Responses API"
            case .anthropic: return "Anthropic Messages"
            }
        }

        public var vendorPrefix: String {
            switch self {
            case .openAIChat: return "openai-compatible"
            case .openAIResponses: return "openai-responses"
            case .anthropic: return "anthropic"
            }
        }

        public var baseURLEnvKey: String {
            switch self {
            case .openAIChat: return "FREEFALL_OPENAI_COMPATIBLE_BASE_URL"
            case .openAIResponses: return "FREEFALL_OPENAI_BASE_URL"
            case .anthropic: return "FREEFALL_ANTHROPIC_BASE_URL"
            }
        }
    }

    /// Concrete backend settings mapped to Freefall's existing provider, Live,
    /// voice-locality, and `--decider` flags.
    public struct BackendMapping: Equatable, Sendable {
        public let provider: String
        public let model: String
        public let liveProvider: String
        public let decider: String
        public let voiceLocal: Bool
        public let usesCustomEndpoint: Bool

        public init(provider: String, model: String, liveProvider: String,
                    decider: String, voiceLocal: Bool, usesCustomEndpoint: Bool = false) {
            self.provider = provider
            self.model = model
            self.liveProvider = liveProvider
            self.decider = decider
            self.voiceLocal = voiceLocal
            self.usesCustomEndpoint = usesCustomEndpoint
        }
    }

    public static let defaultCustomEndpointURL = "http://127.0.0.1:8000/v1"

    /// Map the profile onto existing backend engine/cascade settings.
    public func backendMapping(customModel: String = "") -> BackendMapping {
        switch self {
        case .googleLiveDuplexJev:
            return BackendMapping(
                provider: "Gemini",
                model: "gemini-3.1-flash-lite",
                liveProvider: "gemini-duplex:gemini-live-duplex-1",
                decider: "google-jev:gemini-decision-2",
                voiceLocal: false
            )
        case .rigLocalUltraFast:
            return BackendMapping(
                provider: "Local",
                model: "looped-qwen38-flash-next-t3",
                liveProvider: LiveProviders.appDefault,
                decider: "rig-edge:auto",
                voiceLocal: true
            )
        case .hybridAuto:
            return BackendMapping(
                provider: "Local",
                model: "looped-qwen38-flash-next-t3",
                liveProvider: "gemini-duplex:gemini-live-duplex-1",
                decider: "google-jev:gemini-decision-2",
                voiceLocal: false
            )
        case .customOpenAICompatible:
            let trimmed = customModel.trimmingCharacters(in: .whitespacesAndNewlines)
            return BackendMapping(
                provider: "Local",
                model: trimmed.isEmpty ? "default" : trimmed,
                liveProvider: LiveProviders.appDefault,
                decider: "local",
                voiceLocal: false,
                usesCustomEndpoint: true
            )
        }
    }

    /// Provider spec passed to `freefall.cli serve --app-provider`.
    public func providerSpec(provider: String, model: String,
                             customFormat: CustomEndpointFormat = .openAIChat) -> String {
        if self == .customOpenAICompatible {
            let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
            return "\(customFormat.vendorPrefix):\(trimmed.isEmpty ? "default" : trimmed)"
        }
        return BrainLaunch.spec(provider: provider, model: model)
    }

    /// Extra `serve` arguments carrying the profile's decider cascade.
    public func serveArguments(voice: BrainLaunch.Voice) -> [String] {
        var args = voice.serveArguments
        let decider = backendMapping().decider
        if !decider.isEmpty {
            args += ["--decider", decider]
        }
        return args
    }

    /// Validated `http://` or `https://` endpoint URL string, or nil when malformed.
    public static func sanitizedEndpointURL(_ raw: String) -> String? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = components.host, !host.isEmpty,
              components.user == nil, components.password == nil,
              components.fragment == nil,
              components.port.map({ (1...65535).contains($0) }) ?? true
        else { return nil }
        return trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
    }

    /// Non-secret environment overrides for the app-managed brain process.
    public func environmentOverrides(customEndpointURL: String,
                                     customFormat: CustomEndpointFormat = .openAIChat) -> [String: String] {
        var env: [String: String] = ["FREEFALL_ENGINE_PROFILE": rawValue]
        if self == .customOpenAICompatible,
           let cleanURL = Self.sanitizedEndpointURL(customEndpointURL) {
            env[customFormat.baseURLEnvKey] = cleanURL
            env["FREEFALL_CUSTOM_API_FORMAT"] = customFormat.rawValue
        }
        return env
    }

    /// Passive inference for existing installs without a saved `engineProfile` key.
    public static func inferred(provider: String, liveProvider: String, voiceLocal: Bool) -> EngineProfile {
        let p = provider.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let l = liveProvider.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if p == "gemini" || l.hasPrefix("gemini-duplex:") {
            return p == "local" ? .hybridAuto : .googleLiveDuplexJev
        }
        if p == "local" && voiceLocal {
            return .rigLocalUltraFast
        }
        return .hybridAuto
    }
}

/// Click execution tiers surfaced in the live cockpit HUD/popover.
public enum ClickTier: String, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
    case cdp
    case jev
    case ax
    case vision

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .cdp: return "CDP"
        case .jev: return "JEV"
        case .ax: return "AX"
        case .vision: return "Vision"
        }
    }

    /// Reference latency in milliseconds before live measurements arrive.
    public var baselineLatencyMs: Int {
        switch self {
        case .cdp: return 4
        case .jev: return 38
        case .ax: return 6
        case .vision: return 120
        }
    }

    /// Map an executor/resolver `via` string onto its click tier.
    public static func from(via: String) -> ClickTier? {
        let v = via.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !v.isEmpty, v != "dry-run", v != "noop", v != "virtual" else { return nil }
        if v.contains("cdp") || v.contains("dom") || v.contains("jev_memory") || v.contains("browser_harness") {
            return .cdp
        }
        if v.contains("jev") || v.contains("decider") {
            return .jev
        }
        if v == "ax" || v.hasPrefix("ax-") || v.hasPrefix("ax_") || v.contains("accessibility") {
            return .ax
        }
        if v.contains("vision") || v.contains("grounder") || v.contains("pid-events") || v.contains("hid-events") || v.contains("quartz") {
            return .vision
        }
        return nil
    }
}

/// Snapshot for one click-tier badge pill (`CDP 4ms`, `JEV 38ms`, `AX 6ms`, `Vision 120ms`).
public struct ClickTierBadge: Equatable, Identifiable, Sendable {
    public let tier: ClickTier
    public let latencyMs: Int
    public let isActive: Bool
    public let measured: Bool

    public var id: ClickTier { tier }
    public var text: String { "\(tier.label) \(latencyMs)ms" }

    public init(tier: ClickTier, latencyMs: Int, isActive: Bool, measured: Bool) {
        self.tier = tier
        self.latencyMs = latencyMs
        self.isActive = isActive
        self.measured = measured
    }
}
