import AppKit
import Foundation
import FreefallClient
import FreefallCore
import SwiftUI
import Testing
@testable import FreefallApp

@Suite("Wave 9 Cockpit Skydive UI")
struct Wave9CockpitUITests {
    @MainActor
    private func makeIsolatedState(suite: String) throws -> (AppState, UserDefaults) {
        let store = try #require(UserDefaults(suiteName: suite))
        store.removePersistentDomain(forName: suite)
        let state = AppState(store: store)
        state.applyBrainSettings = {}
        return (state, store)
    }

    @Test func engineProfileCatalogAndTitles() {
        #expect(EngineProfile.allCases == [
            .googleLiveDuplexJev,
            .rigLocalUltraFast,
            .hybridAuto,
            .customOpenAICompatible,
        ])
        #expect(EngineProfile.allCases.map(\.title) == [
            "Google Live Duplex + JEV",
            "RIG Local Ultra-Fast",
            "Hybrid Auto",
            "Custom OpenAI-Compatible Endpoint",
        ])
    }

    @MainActor
    @Test func engineProfilePersistsInUserDefaultsAndMapsBackendSettings() throws {
        let suite = "ai.freefall.wave9-profile-persist.\(UUID().uuidString)"
        let (state, store) = try makeIsolatedState(suite: suite)
        defer { store.removePersistentDomain(forName: suite) }

        var applyCount = 0
        state.applyBrainSettings = { applyCount += 1 }

        // 1. Google Live Duplex + JEV
        state.selectEngineProfile(.googleLiveDuplexJev)
        #expect(state.provider == "Gemini")
        #expect(state.model == "gemini-3.1-flash-lite")
        #expect(state.liveProvider == "gemini-duplex:gemini-live-duplex-1")
        #expect(state.voiceLocal == false)
        #expect(state.providerSpec == "gemini:gemini-3.1-flash-lite")
        #expect(state.brainArguments.contains("--decider"))
        #expect(state.brainArguments.contains("google-jev:gemini-decision-2"))
        #expect(state.cockpitHUD.activeEngineName == "Google Live Duplex + JEV")

        // 2. RIG Local Ultra-Fast
        state.selectEngineProfile(.rigLocalUltraFast)
        #expect(state.provider == "Local")
        #expect(state.model == "looped-qwen38-flash-next-t3")
        #expect(state.voiceLocal == true)
        #expect(state.brainArguments.contains("--stt"))
        #expect(state.brainArguments.contains("rig-edge:auto"))

        // 3. Hybrid Auto
        state.selectEngineProfile(.hybridAuto)
        #expect(state.provider == "Local")
        #expect(state.liveProvider == "gemini-duplex:gemini-live-duplex-1")
        #expect(state.voiceLocal == false)
        #expect(state.brainArguments.contains("google-jev:gemini-decision-2"))

        // 4. Custom OpenAI-Compatible Endpoint (#2067) + persistence across relaunch
        state.model = "qwen3-vl-local"
        state.selectEngineProfile(.customOpenAICompatible)
        state.customEndpointURL = "http://127.0.0.1:8111/v1/"
        state.customEndpointFormat = .openAIChat
        state.applyCustomEndpointSettings()

        #expect(state.providerSpec == "openai-compatible:qwen3-vl-local")
        #expect(state.brainExtraEnvironment["FREEFALL_OPENAI_COMPATIBLE_BASE_URL"] == "http://127.0.0.1:8111/v1")
        #expect(state.brainExtraEnvironment["FREEFALL_CUSTOM_API_FORMAT"] == "openai-chat")
        #expect(state.brainExtraEnvironment["FREEFALL_ENGINE_PROFILE"] == EngineProfile.customOpenAICompatible.rawValue)
        #expect(applyCount == 5)

        // Relaunch from same UserDefaults suite restores profile + custom endpoint settings
        let relaunched = AppState(store: store)
        #expect(relaunched.engineProfile == .customOpenAICompatible)
        #expect(relaunched.engineProfileExplicit == true)
        #expect(relaunched.customEndpointURL == "http://127.0.0.1:8111/v1/")
        #expect(relaunched.customEndpointFormat == .openAIChat)
        #expect(relaunched.providerSpec == "openai-compatible:qwen3-vl-local")
    }

    @Test func customEndpointSanitizationAndChildEnvKeyGuard() {
        #expect(EngineProfile.sanitizedEndpointURL("https://api.example.com/v1/") == "https://api.example.com/v1")
        #expect(EngineProfile.sanitizedEndpointURL("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1")
        #expect(EngineProfile.sanitizedEndpointURL("https://user:secret@api.example.com/v1") == nil)
        #expect(EngineProfile.sanitizedEndpointURL("file:///etc/passwd") == nil)
        #expect(EngineProfile.sanitizedEndpointURL("not a url") == nil)

        // Extra environment must never smuggle API keys or owner tokens.
        let env = BrainLaunch.childEnvironment(
            base: ["PATH": "/usr/bin"],
            keys: [:],
            ownerToken: "real-token",
            extraEnvironment: [
                "FREEFALL_OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:8111/v1",
                "OPENAI_API_KEY": "sk-must-not-pass",
                BrainLaunch.ownerTokenEnv: "spoofed-token",
            ]
        )
        #expect(env["FREEFALL_OPENAI_COMPATIBLE_BASE_URL"] == "http://127.0.0.1:8111/v1")
        #expect(env["OPENAI_API_KEY"] == nil)
        #expect(env[BrainLaunch.ownerTokenEnv] == "real-token")
    }

    @MainActor
    @Test func clickTierHUDDefaultsAndLiveUpdates() throws {
        let suite = "ai.freefall.wave9-hud.\(UUID().uuidString)"
        let (state, store) = try makeIsolatedState(suite: suite)
        defer { store.removePersistentDomain(forName: suite) }

        let hud = state.cockpitHUD
        #expect(hud.badges.map(\.text) == ["CDP 4ms", "JEV 38ms", "AX 6ms", "Vision 120ms"])
        #expect(hud.activeTier == nil)

        // Command completion via CDP updates active tier + measured latency
        let cdpCmd = WireCommand(cmdID: "c1", line: "click 100 200", mode: "background")
        var cdpOut = ExecOutcome(ok: true, via: "cdp_dom")
        cdpOut.observed["latency_ms"] = "3.2"
        state.commandDone(cdpCmd, cdpOut)
        #expect(hud.activeTier == .cdp)
        #expect(hud.badges.first(where: { $0.tier == .cdp })?.text == "CDP 3ms")
        #expect(hud.badges.first(where: { $0.tier == .cdp })?.isActive == true)

        // JEV / AX / Vision tier parsing
        #expect(ClickTier.from(via: "jev_memory") == .cdp)
        #expect(ClickTier.from(via: "jev+decider") == .jev)
        #expect(ClickTier.from(via: "ax-press") == .ax)
        #expect(ClickTier.from(via: "grounder:vision") == .vision)
        #expect(ClickTier.from(via: "dry-run") == nil)

        // Clock update updates AX tier latency
        hud.recordClock(via: "ax-press", dispatchMs: 5.4)
        #expect(hud.activeTier == .ax)
        #expect(hud.badges.first(where: { $0.tier == .ax })?.text == "AX 5ms")

        // Engine label updates from profile + reported provider/decider
        hud.apply(
            profile: .googleLiveDuplexJev,
            reportedProvider: "gemini:gemini-3.1-flash-lite",
            reportedDecider: "google-jev:gemini-decision-2",
            liveDetail: "gemini-live-duplex-1 · 1 fps"
        )
        #expect(hud.activeEngineName == "gemini-live-duplex-1 + gemini-decision-2")
    }

    @MainActor
    @Test func swiftUICockpitViewsLayOutCleanly() throws {
        _ = NSApplication.shared
        let suite = "ai.freefall.wave9-views.\(UUID().uuidString)"
        let (state, store) = try makeIsolatedState(suite: suite)
        defer { store.removePersistentDomain(forName: suite) }

        state.selectEngineProfile(.customOpenAICompatible)
        let hudHost = NSHostingController(rootView: CockpitStatusHUDView(hud: state.cockpitHUD))
        let hudSize = hudHost.sizeThatFits(in: CGSize(width: 332, height: 120))
        #expect(hudSize.width > 0 && hudSize.height > 24 && hudSize.height < 100)

        let pickerHost = NSHostingController(rootView: EngineProfilePickerView(state: state))
        let pickerSize = pickerHost.sizeThatFits(in: CGSize(width: 460, height: 300))
        #expect(pickerSize.width > 0 && pickerSize.height > 40)
    }
}
