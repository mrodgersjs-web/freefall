import Foundation
import Testing
@testable import FreefallClient

/// Live check against the real ElevenLabs API, only when FREEFALL_LIVE_ELEVEN=1.
/// Skipped otherwise so a normal `swift test` never needs the network or a key.
@Suite struct ElevenLabsLiveTests {
    final class CountingSink: PCMSink, @unchecked Sendable {
        var bytes = 0
        var chunks = 0
        var firstAt: Date?
        let t0 = Date()
        func play(_ pcm: Data) {
            if firstAt == nil { firstAt = Date() }
            bytes += pcm.count; chunks += 1
        }
        func flush() {}
    }

    @Test func speaksWithTheRealKey() async throws {
        guard ProcessInfo.processInfo.environment["FREEFALL_LIVE_ELEVEN"] == "1" else { return }
        let key = try #require(KeychainStore.read(account: "ELEVENLABS_API_KEY"))
        let sink = CountingSink()
        let s = ElevenLabsSpeech(key: key, sink: sink)
        s.onError = { print("ELEVEN_ERROR \($0)") }
        s.speak("The frontmost app is Safari, and its main heading is Freefall.")
        for _ in 0..<200 where sink.bytes == 0 { try await Task.sleep(nanoseconds: 25_000_000) }
        let ttfb = sink.firstAt.map { $0.timeIntervalSince(sink.t0) } ?? -1
        print("ELEVEN_LIVE bytes=\(sink.bytes) chunks=\(sink.chunks) ttfb=\(String(format: "%.2f", ttfb))s")
        #expect(sink.bytes > 8_000, "no PCM arrived")
        s.stop()
    }
}
