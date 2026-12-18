import Foundation
import FreefallClient
import Testing

@Suite("Wave 17 Audio Latency Pipeline")
struct Wave17AudioLatencyPipelineTests {
    private func pcmChunk(ms: Int, byte: UInt8) -> Data {
        Data(repeating: byte, count: Int(StreamingPCM24kBuffer.bytesPerMs) * ms)
    }

    @Test func jitterBufferOrdersSequencesAdaptsTargetAndFlushesUnder20ms() {
        var hardwareFlushes = 0
        let buf = StreamingPCM24kBuffer(initialTargetMs: 25.0) {
            hardwareFlushes += 1
        }

        // Out-of-order arrival reorders cleanly by sequence; duplicates dropped.
        #expect(buf.enqueue(pcmChunk(ms: 15, byte: 0x03), seq: 3, now: 100.0) == true)
        #expect(buf.enqueue(pcmChunk(ms: 15, byte: 0x01), seq: 1, now: 100.02) == true)
        #expect(buf.enqueue(pcmChunk(ms: 15, byte: 0x02), seq: 2, now: 100.04) == true)
        #expect(buf.enqueue(pcmChunk(ms: 15, byte: 0x99), seq: 2, now: 100.05) == false)

        #expect(buf.telemetry.bufferedMs == 45.0)
        #expect(buf.telemetry.packetsDropped == 1)
        let drained = buf.drainReady()
        #expect(drained.map { $0.first } == [0x01, 0x02, 0x03])
        #expect(buf.telemetry.packetsPlayed == 3)
        #expect(buf.telemetry.bufferedMs == 0.0)

        // High arrival jitter adapts target strictly inside 20-80 ms
        var t = 200.0
        for seq: UInt64 in 10..<26 {
            t += (seq % 2 == 0) ? 0.18 : 0.004
            buf.enqueue(pcmChunk(ms: 20, byte: UInt8(seq)), seq: seq, now: t)
        }
        let preFlush = buf.telemetry
        #expect(preFlush.targetMs >= StreamingPCM24kBuffer.minTargetMs)
        #expect(preFlush.targetMs <= StreamingPCM24kBuffer.maxTargetMs)
        #expect(preFlush.bufferedMs > 0)

        // Flush clears queued playback in <20ms and invokes hardware flush hook
        let flushMs = buf.flush(reason: "audio_flush")
        #expect(flushMs < 20.0)
        #expect(hardwareFlushes == 1)
        #expect(buf.telemetry.bufferedMs == 0.0)
        #expect(buf.telemetry.flushCount == 1)
        #expect(buf.telemetry.lastFlushMs < 20.0)

        // Stale packet <= flushed sequence rejected; newer accepted
        #expect(buf.enqueue(pcmChunk(ms: 20, byte: 0xAA), seq: 20, now: 210.0) == false)
        #expect(buf.enqueue(pcmChunk(ms: 20, byte: 0xBB), seq: 26, now: 210.02) == true)
    }

    @Test func echoGuardSuppressesTTSWhileUserVADActiveAndTracksFallbackTransitions() {
        let buf = StreamingPCM24kBuffer(initialTargetMs: 30.0)
        buf.userVADActive = true
        #expect(buf.enqueue(pcmChunk(ms: 20, byte: 0x11), seq: 1, now: 10.0) == false)
        #expect(buf.telemetry.suppressedEchoChunks == 1)
        #expect(buf.telemetry.bufferedMs == 0.0)

        buf.userVADActive = false
        #expect(buf.enqueue(pcmChunk(ms: 20, byte: 0x22), seq: 2, now: 10.02) == true)
        #expect(buf.telemetry.packetsReceived == 1)

        buf.recordFallbackTransition(to: "local:whisper-18092+kokoro-18093")
        #expect(buf.telemetry.fallbackTransitions == 1)
        #expect(buf.telemetry.activeVoiceRoute == "local:whisper-18092+kokoro-18093")
    }
}
