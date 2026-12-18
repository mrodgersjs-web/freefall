import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Wave 4 Swift regression tests:
/// - #1973 macOS push-to-talk audio ducking (`PushToTalkAudioDucker`)
/// - #2047 Guide spoken replies (`say` + Guide `answer` card dedup and lifecycle)
@Suite struct Wave4VoiceAndGuideTests {
    final class FakeVolumeControl: SystemAudioVolumeControlling {
        var volume: Float?
        var writes: [Float] = []

        init(volume: Float?) { self.volume = volume }

        func readOutputVolume() -> Float? { volume }

        @discardableResult
        func writeOutputVolume(_ newVolume: Float) -> Bool {
            volume = newVolume
            writes.append(newVolume)
            return true
        }
    }

    // MARK: - #1973 Push-to-talk audio ducking

    @Test func duckerLowersVolumeDuringPushToTalkAndRestoresExactLevel() {
        let ctrl = FakeVolumeControl(volume: 0.80)
        let ducker = PushToTalkAudioDucker(controller: ctrl, enabled: true, duckRatio: 0.25, minDuckedVolume: 0.05)

        ducker.duck()
        #expect(ducker.isDucked)
        #expect(abs((ctrl.volume ?? 0) - 0.20) < 0.001)

        // Idempotent second duck does not double-attenuate.
        ducker.duck()
        #expect(ctrl.writes.count == 1)

        ducker.restore()
        #expect(!ducker.isDucked)
        #expect(abs((ctrl.volume ?? 0) - 0.80) < 0.001)

        // Idempotent second restore writes nothing more.
        ducker.restore()
        #expect(ctrl.writes.count == 2)
    }

    @Test func duckerRespectsManualUserVolumeChangeWhileDucked() {
        let ctrl = FakeVolumeControl(volume: 0.80)
        let ducker = PushToTalkAudioDucker(controller: ctrl, enabled: true, duckRatio: 0.25, minDuckedVolume: 0.05)

        ducker.duck()
        #expect(abs((ctrl.volume ?? 0) - 0.20) < 0.001)

        // User turns macOS volume up manually while push-to-talk is held.
        ctrl.volume = 0.65
        ducker.restore()
        #expect(!ducker.isDucked)
        #expect(abs((ctrl.volume ?? 0) - 0.65) < 0.001)
        #expect(ctrl.writes.count == 1)  // never clobbered the user's manual volume
    }

    @Test func duckerSkipsMutedOrAlreadyQuietDevicesAndRestoresOnDeinit() {
        let muted = FakeVolumeControl(volume: 0.0)
        let dMuted = PushToTalkAudioDucker(controller: muted)
        dMuted.duck()
        #expect(!dMuted.isDucked && muted.writes.isEmpty)

        let quiet = FakeVolumeControl(volume: 0.04)
        let dQuiet = PushToTalkAudioDucker(controller: quiet, minDuckedVolume: 0.05)
        dQuiet.duck()
        #expect(!dQuiet.isDucked && quiet.writes.isEmpty)

        let ctrl = FakeVolumeControl(volume: 0.60)
        do {
            let scoped = PushToTalkAudioDucker(controller: ctrl)
            scoped.duck()
            #expect(scoped.isDucked)
            #expect(abs((ctrl.volume ?? 0) - 0.15) < 0.001)
        }
        // deinit restored the original output level automatically.
        #expect(abs((ctrl.volume ?? 0) - 0.60) < 0.001)
    }

    // MARK: - #2047 Guide spoken replies

    @MainActor @Test func guideAnswerCardSpeaksAndDeduplicatesIdenticalSay() throws {
        var cfg = SessionConfig()
        cfg.mode = .guide
        let s = ClientSession(config: cfg)
        let speech = FakeSpeech()
        s.speaker = speech

        // 1. Guide `answer "..."` draw command speaks even without an overlay window.
        let answerSpec = DrawSpec(shape: .answer, text: "Click Settings in the top right.")
        let wire = WireCommand(cmdID: "c_1", line: #"answer "Click Settings in the top right.""#, mode: "guide")
        s.runDraw(wire, answerSpec, mapping: nil, element: nil, ticket: UUID())
        #expect(speech.spoken == ["Click Settings in the top right."])

        // 2. Identical `say` right after `answer` in the same turn never double-speaks.
        let sayEnv = Envelope(type: EventType.say, ts: 0, data: ["text": "Click Settings in the top right."])
        s.handle(sayEnv)
        #expect(speech.spoken.count == 1)

        // 3. A new user turn clears dedup so repeating the Guide reply speaks again.
        s.beginTalk()
        s.handle(sayEnv)
        #expect(speech.spoken.count == 2)

        // 4. While Live is speaking itself, Guide `answer` stays silent.
        s.handle(Envelope(type: EventType.liveState, ts: 0, data: ["on": true, "provider": "gemini-duplex:gemini-live-duplex-1"]))
        let answer2 = DrawSpec(shape: .answer, text: "Live already said this.")
        s.runDraw(WireCommand(cmdID: "c_2", line: #"answer "Live already said this.""#, mode: "guide"),
                  answer2, mapping: nil, element: nil, ticket: UUID())
        #expect(speech.spoken.count == 2)
    }
}
