import AVFoundation
import Foundation
import Testing
@testable import FreefallClient

/// Spoken replies: the on-device voice renders real audio for a `say` line.
/// Rendered to buffers with AVSpeechSynthesizer.write, never played.
/// FREEFALL_REPLY_WAV=<path> also writes the audio to a WAV there, so a
/// speech-to-text check can compare it with the reply text (README: Voice that stays on your Mac).
@Suite struct SpokenReplyTests {
    static let reply = "I typed hello"

    /// Renders `u` and returns (frames, sample rate, peak 0...1).
    static func render(_ u: AVSpeechUtterance, to path: String?) async -> (frames: Int, rate: Double, peak: Float) {
        let synth = AVSpeechSynthesizer()
        var frames = 0, rate = 0.0
        var peak: Float = 0
        var file: AVAudioFile?
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            var finished = false
            synth.write(u) { buffer in
                guard !finished else { return }
                guard let pcm = buffer as? AVAudioPCMBuffer, pcm.frameLength > 0 else {
                    finished = true  // an empty buffer marks the end
                    done.resume()
                    return
                }
                frames += Int(pcm.frameLength)
                rate = pcm.format.sampleRate
                if let ch = pcm.floatChannelData?[0] {
                    for i in 0..<Int(pcm.frameLength) { peak = max(peak, abs(ch[i])) }
                } else if let ch = pcm.int16ChannelData?[0] {
                    for i in 0..<Int(pcm.frameLength) { peak = max(peak, abs(Float(ch[i]) / 32768)) }
                }
                if let path {
                    if file == nil {
                        file = try? AVAudioFile(forWriting: URL(fileURLWithPath: path), settings: pcm.format.settings,
                                                commonFormat: pcm.format.commonFormat, interleaved: pcm.format.isInterleaved)
                    }
                    try? file?.write(from: pcm)
                }
            }
        }
        return (frames, rate, peak)
    }

    @Test func onDeviceVoiceRendersTheReply() async throws {
        let speech = SystemSpeech()
        #expect(speech.utterance("   ") == nil)  // a blank line is never spoken
        let u = try #require(speech.utterance("  \(Self.reply)\n"))
        #expect(u.speechString == Self.reply)
        let out = ProcessInfo.processInfo.environment["FREEFALL_REPLY_WAV"]
        let r = await Self.render(u, to: out)
        #expect(r.rate > 0)
        let seconds = Double(r.frames) / r.rate
        // Three words at normal speed: well under a second is silence or a
        // stub, several seconds a stuck voice.
        #expect(seconds > 0.4 && seconds < 5, "rendered \(seconds) s")
        #expect(r.peak > 0.05, "peak \(r.peak): the audio is not silent")
    }
}

/// ElevenLabs engine: request shape and streamed playback, with a fake fetch
/// (no network). The engine is the one Settings > Voice calls for the cloud voice.
@Suite struct ElevenLabsSpeechTests {
    final class Sink: PCMSink {
        var chunks: [Int] = []
        var flushed = 0
        func play(_ pcm: Data) { chunks.append(pcm.count) }
        func flush() { flushed += 1 }
    }

    @Test func requestCarriesTheKeyAndPcm24000Stream() throws {
        let s = ElevenLabsSpeech(key: "test-key", voice: "EXAVITQu4vr4xnSDxMaL", rate: 0.5)
        let r = s.request(for: "hello")
        #expect(r.url?.absoluteString.contains("/v1/text-to-speech/EXAVITQu4vr4xnSDxMaL/stream") == true)
        #expect(r.url?.absoluteString.contains("output_format=pcm_24000") == true)
        #expect(r.value(forHTTPHeaderField: "xi-api-key") == "test-key")
        let body = try JSONSerialization.jsonObject(with: r.httpBody ?? Data()) as? [String: Any]
        #expect(body?["model_id"] as? String == "eleven_flash_v2_5")
        #expect(body?["text"] as? String == "hello")
    }

    @Test func speakStreamsPcmInChunksThenFlushes() async throws {
        let sink = Sink()
        let pcm = Data(repeating: 1, count: 12_000)   // 250 ms at 24 kHz PCM16
        let fake: OpenAISpeech.Fetch = { _ in
            AsyncThrowingStream { c in
                c.yield(pcm.prefix(6_000)); c.yield(pcm.dropFirst(6_000)); c.finish()
            }
        }
        let s = ElevenLabsSpeech(key: "k", voice: "EXAVITQu4vr4xnSDxMaL", sink: sink, fetch: fake)
        s.speak("  hello there  ")
        // wait for the worker to drain
        for _ in 0..<50 where sink.chunks.isEmpty { try await Task.sleep(nanoseconds: 20_000_000) }
        #expect(sink.chunks.count >= 2)
        #expect(sink.chunks.reduce(0, +) == 12_000)
        s.stop()
        #expect(sink.flushed >= 1)
    }

    @Test func fallsBackToTheDeviceVoiceOnAnError() async throws {
        let sink = Sink()
        final class Fallback: SpeechEngine, @unchecked Sendable {
            var name: String { "fallback" }
            var spoken: [String] = []
            func speak(_ text: String) { spoken.append(text) }
            func stop() {}
        }
        let fb = Fallback()
        let boom: OpenAISpeech.Fetch = { _ in
            AsyncThrowingStream { c in c.finish(throwing: OpenAISpeech.FetchError.status(401)) }
        }
        let s = ElevenLabsSpeech(key: "k", voice: "EXAVITQu4vr4xnSDxMaL", sink: sink, fallback: fb, fetch: boom)
        s.speak("hello")
        for _ in 0..<50 where fb.spoken.isEmpty { try await Task.sleep(nanoseconds: 20_000_000) }
        #expect(fb.spoken == ["hello"])
    }

    @Test func kokoroEngineTargetsLanSpeechEndpointWith24kPCM() {
        let s = Speech.make(SpeechSettings(enabled: true, engine: .kokoro, voice: nil, rate: 0.5), openAIKey: { nil })
        let engine = s as? OpenAISpeech
        #expect(engine != nil)
        #expect(engine?.name == "kokoro")
        let req = engine!.request(for: "Ready.")
        #expect(req.url == SpeechSettings.kokoroDefaultEndpoint)
        let body = (try? JSONSerialization.jsonObject(with: req.httpBody ?? Data())) as? [String: Any]
        #expect(body?["model"] as? String == "kokoro-82m")
        #expect(body?["voice"] as? String == SpeechSettings.kokoroDefaultVoice)
        #expect(body?["response_format"] as? String == "pcm")
    }
}
