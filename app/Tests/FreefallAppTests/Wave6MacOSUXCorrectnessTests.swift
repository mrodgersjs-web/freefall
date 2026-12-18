import Foundation
import Testing
@testable import FreefallApp
@testable import FreefallClient
@testable import FreefallCore

/// Wave 6 macOS UX correctness regression tests (#2051, #2050, #2034, #2045).
@Suite(.serialized) struct Wave6MacOSUXCorrectnessTests {

    // MARK: - #2051: open "/System/Applications/TextEdit.app"

    @Test func openTargetResolvesAppBundlePathsInsideStandardAppDirectories() {
        let home = "/Homes/me"
        let folders: Set<String> = ["/Homes/me", "/Homes/me/Downloads", "/Applications"]
        let apps: [String: [String]] = [
            "/Applications": ["Safari.app", "Notes.txt"],
            "/System/Applications": ["TextEdit.app", "Notes.app"],
            "/System/Applications/Utilities": ["Terminal.app"],
            "/Homes/me/Applications": ["Tool.app"],
        ]
        func resolve(_ name: String) -> OpenTarget? {
            OpenTarget.resolve(name, home: home, isFolder: { folders.contains($0) }, list: { apps[$0] ?? [] })
        }

        #expect(resolve("/System/Applications/TextEdit.app") == .app(path: "/System/Applications/TextEdit.app"))
        #expect(resolve("/system/applications/textedit.app") == .app(path: "/System/Applications/TextEdit.app"))
        #expect(resolve("~/Applications/Tool.app") == .app(path: "/Homes/me/Applications/Tool.app"))
        #expect(resolve("/System/Applications/Utilities/Terminal.app") == .app(path: "/System/Applications/Utilities/Terminal.app"))

        // Security boundaries remain enforced: non-app files, arbitrary dirs, and traversal are refused.
        #expect(resolve("/Applications/Notes.txt") == nil)
        #expect(resolve("/tmp/Evil.app") == nil)
        #expect(resolve("/etc/passwd") == nil)
        #expect(resolve("/System/Applications/../etc/passwd") == nil)
        #expect(resolve("/System/Applications/Missing.app") == nil)
    }

    @Test func executorLaunchServicesFallbackResolvesStandardAppPathsAndRefusesUntrustedDirs() {
        let resolved = Executor.resolveAppPathViaLaunchServices(
            "/System/Applications/TextEdit.app",
            home: "/Homes/me",
            bundleID: { $0.path == "/System/Applications/TextEdit.app" ? "com.apple.TextEdit" : nil },
            urlForBundleID: { $0 == "com.apple.TextEdit" ? URL(fileURLWithPath: "/System/Applications/TextEdit.app") : nil },
            isPackage: { _ in false }
        )
        #expect(resolved == .app(path: "/System/Applications/TextEdit.app"))

        let untrusted = Executor.resolveAppPathViaLaunchServices(
            "/tmp/TextEdit.app",
            home: "/Homes/me",
            bundleID: { _ in "com.apple.TextEdit" },
            urlForBundleID: { _ in URL(fileURLWithPath: "/System/Applications/TextEdit.app") },
            isPackage: { _ in true }
        )
        #expect(untrusted == nil)

        // Live macOS host check: /System/Applications/TextEdit.app must resolve instead of open_not_found.
        if FileManager.default.fileExists(atPath: "/System/Applications/TextEdit.app") {
            let ex = Executor(mode: .dryRun, poster: RecordingPoster())
            #expect(ex.resolveOpen("/System/Applications/TextEdit.app") == .app(path: "/System/Applications/TextEdit.app"))
        }
    }

    // MARK: - #2050: provider switch / key save restarts brain in-process

    @MainActor
    @Test func switchingFromLocalToAnthropicPromptsDisclosureAndStartsBrainOnAccept() {
        let state = onboardingState()
        state.provider = "Local"
        state.model = "qwen3-vl:4b-instruct"
        state.autoStartBrain = true
        state.brainURL = "ws://127.0.0.1:8765/v1/session"
        state.consent = Disclosure.Consent(accepted: [])  // previously accepted on-Mac disclosure

        var running = true
        var stops = 0
        var disclosures = 0
        var startedSpecs: [String] = []
        state.brainIsRunning = { running }
        state.stopOwnBrain = { stops += 1; running = false }
        state.showDisclosure = { disclosures += 1 }
        state.ensureBrain = { [unowned state] _, _ in startedSpecs.append(state.brainProviderSpec) }

        state.provider = "Anthropic"
        state.model = "claude-sonnet-5-5"
        state.brainSettingsChanged()

        #expect(stops == 1, "old local brain stopped before switching to Anthropic")
        #expect(state.needsDisclosure, "updated disclosure requested immediately instead of leaving brain dead")
        #expect(disclosures == 1)
        #expect(state.brainNote?.contains("Anthropic") == true)
        #expect(startedSpecs.isEmpty, "nothing starts until updated disclosure is accepted")

        // Accepting the updated disclosure immediately starts the new Anthropic brain in-process.
        state.acceptDisclosure()
        #expect(state.disclosureAccepted)
        #expect(startedSpecs == ["anthropic:claude-sonnet-5-5"])
    }

    @MainActor
    @Test func savingKeyWithStoppedBrainStartsBrainInProcessWhenConsentCoversProvider() {
        let state = onboardingState()
        state.provider = "Anthropic"
        state.model = "claude-sonnet-5-5"
        state.autoStartBrain = true
        state.brainURL = "ws://127.0.0.1:8765/v1/session"
        state.consent = Disclosure.Consent(accepted: ["Anthropic"])

        var startedSpecs: [String] = []
        state.brainIsRunning = { false }
        state.ensureBrain = { [unowned state] _, _ in startedSpecs.append(state.brainProviderSpec) }

        state.keySaved(account: "ANTHROPIC_API_KEY")
        #expect(startedSpecs == ["anthropic:claude-sonnet-5-5"])
    }

    // MARK: - #2034: stale truncated element table invalidation

    @MainActor
    @Test func publishTableSendsFullTableWhenTruncatedFlagTransitionsAndReusesWhenStable() throws {
        let session = ClientSession(config: SessionConfig())
        session.connection.pingInterval = 0
        let dummyTask = URLSession.shared.webSocketTask(with: session.connection.url)
        session.connection.urlSession(URLSession.shared, webSocketTask: dummyTask, didOpenWithProtocol: nil)

        var sent: [AXElements] = []
        session.connection.sentTap = { env in
            guard env.type == EventType.axElements,
                  let msg = try? env.payload(AXElements.self) else { return }
            sent.append(msg)
        }

        let display = DisplayGeometry(id: 1, x: 0, y: 0, widthPt: 800, heightPt: 600, scale: 1)
        let mapping = Mapping(shotW: 800, shotH: 600, display: display)
        var info = AXElementInfo(role: "AXButton", title: "Submit", x: 10, y: 10, w: 80, h: 24)
        info.n = 1
        let snap = ElementSnapshot(role: "AXButton", name: "Submit", frame: [10, 10, 80, 24], enabled: true, pid: 1)
        let entries = [ElementEntry(info: info, actionable: true, snapshot: snap, ref: AXNode.application(pid: 1))]

        // 1. Complete table (truncated = false) -> full payload, truncated nil.
        session.publishTable(seq: 1, mapping: mapping, entries: entries, truncated: false)
        // 2. Same entries, now truncated = true -> MUST send full table with truncated = true (new table id).
        session.publishTable(seq: 2, mapping: mapping, entries: entries, truncated: true)
        // 3. Same entries, still truncated = true -> stable, sends unchanged = true reusing table id.
        session.publishTable(seq: 3, mapping: mapping, entries: entries, truncated: true)
        // 4. Same entries, truncated = false again -> MUST send full table clearing truncated.
        session.publishTable(seq: 4, mapping: mapping, entries: entries, truncated: false)

        #expect(sent.count == 4)
        #expect(sent[0].elements?.count == 1 && sent[0].unchanged == nil && sent[0].truncated == nil)
        #expect(sent[1].elements?.count == 1 && sent[1].unchanged == nil && sent[1].truncated == true)
        #expect(sent[1].table != sent[0].table)
        #expect(sent[2].elements == nil && sent[2].unchanged == true && sent[2].table == sent[1].table)
        #expect(sent[3].elements?.count == 1 && sent[3].unchanged == nil && sent[3].truncated == nil)
        #expect(sent[3].table != sent[1].table)
    }

    // MARK: - #2045: separate cloud planning vs cloud transcription disclosure

    @MainActor
    @Test func connectedIndicatorDistinguishesCloudPlanningFromCloudTranscriptionAlone() {
        func connectState(provider: String, model: String, created: SessionCreated) -> AppState {
            let state = onboardingState()
            state.provider = provider
            state.model = model
            state.live = false
            state.listening = false
            state.consent = Disclosure.Consent(accepted: ["OpenAI", "Anthropic"])
            let s = ClientSession(config: SessionConfig())
            state.session = s
            state.status = .connecting
            state.wire(s)
            s.events.connected(created)
            state.label = .thinking
            return state
        }

        // Case 1: Cloud planning (OpenAI) + STT off.
        let cloudPlanner = connectState(
            provider: "OpenAI",
            model: "gpt-6-luna",
            created: SessionCreated(session: "s1", provider: "openai:gpt-6-luna", decider: "local", stt: "off", voice_local: false)
        )
        #expect(cloudPlanner.menuBarTitle == "Screen → OpenAI")
        #expect(cloudPlanner.sendingText == "Sending your screen and app text to OpenAI")
        cloudPlanner.label = .idle
        #expect(cloudPlanner.menuBarTitle == "Shared with OpenAI when you ask")
        #expect(cloudPlanner.sendingText == "Shared with OpenAI when you ask: your screen and app text")

        // Case 2: Local planning (Ollama on Mac) + Cloud transcription ONLY (OpenAI).
        let cloudVoiceOnly = connectState(
            provider: "Local",
            model: "qwen3-vl:4b-instruct",
            created: SessionCreated(session: "s2", provider: "ollama:qwen3-vl:4b-instruct", decider: "local",
                                    stt: "openai:gpt-4o-mini-transcribe", voice_local: false)
        )
        #expect(cloudVoiceOnly.menuBarTitle == "Voice → OpenAI")
        #expect(cloudVoiceOnly.sendingText == "Sending your voice to OpenAI for transcription; your screen and app text stay on this Mac")
        #expect(!cloudVoiceOnly.menuBarTitle.contains("Screen →"))
        cloudVoiceOnly.label = .idle
        #expect(cloudVoiceOnly.menuBarTitle == "Voice shared with OpenAI when you talk")
        #expect(cloudVoiceOnly.sendingText == "Voice shared with OpenAI for transcription when you talk; your screen and app text stay on this Mac")

        // Case 3: Cloud planning (Anthropic) + different cloud transcription (OpenAI).
        let splitCloud = connectState(
            provider: "Anthropic",
            model: "claude-sonnet-5-5",
            created: SessionCreated(session: "s3", provider: "anthropic:claude-sonnet-5-5", decider: "local",
                                    stt: "openai:gpt-4o-mini-transcribe", voice_local: false)
        )
        #expect(splitCloud.menuBarTitle == "Screen → Anthropic · Voice → OpenAI")
        #expect(splitCloud.sendingText == "Sending your screen and app text to Anthropic; voice transcription to OpenAI")

        // Case 4: Conservative fallback when Live is on (audio + video stream together).
        let rolesWithLive = Disclosure.roles(
            brainProvider: "ollama:qwen3-vl:4b-instruct",
            brainDecider: "local",
            brainSTT: "openai:gpt-4o-mini-transcribe",
            voiceLocal: false,
            liveOn: true
        )
        #expect(rolesWithLive == nil)
    }
}
