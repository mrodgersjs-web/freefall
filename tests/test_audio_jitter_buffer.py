"""Wave 17 tests: 24kHz PCM streaming jitter buffer, adaptive 20-80ms target,
sequence tracking, <20ms barge-in flush, and user pre-roll utterance retention.
"""

from __future__ import annotations

import io
import wave

from freefall.audio.jitter import (
    PCM24K_BYTES_PER_MS,
    PCM24K_RATE,
    StreamingJitterBuffer,
    pcm16_to_wav,
    pcm_duration_ms,
)


def _pcm_ms(ms: int, byte_val: int = 1) -> bytes:
    return bytes([byte_val & 0xFF]) * (PCM24K_BYTES_PER_MS * ms)


def test_jitter_buffer_sequence_ordering_and_adaptive_20_to_80ms_target():
    buf = StreamingJitterBuffer(initial_target_ms=25.0)
    assert buf.min_target_ms == 20.0
    assert buf.max_target_ms == 80.0

    # Out-of-order packets (seq 3, 1, 2) reorder strictly by sequence; duplicate seq 2 dropped.
    t = 100.0
    assert buf.push(_pcm_ms(15, 3), seq=3, now=t) is True
    assert buf.push(_pcm_ms(15, 1), seq=1, now=t + 0.02) is True
    assert buf.push(_pcm_ms(15, 2), seq=2, now=t + 0.04) is True
    assert buf.push(_pcm_ms(15, 9), seq=2, now=t + 0.05) is False  # duplicate dropped
    assert buf.stats["packets_dropped"] == 1
    assert buf.buffered_ms == 45.0

    drained = buf.drain_ready()
    assert [c[0] for c in drained] == [1, 2, 3]
    assert buf.buffered_ms == 0.0

    # High arrival jitter pushes target up, strictly bounded <= 80.0 ms
    t2 = 200.0
    for i in range(10, 30):
        t2 += 0.25 if i % 2 == 0 else 0.005
        buf.push(_pcm_ms(20, i), seq=i, now=t2)
    assert 20.0 <= buf.target_ms <= 80.0
    assert buf.jitter_ms > 0.0


def test_barge_in_flush_cuts_under_20ms_and_retains_user_preroll_utterance():
    buf = StreamingJitterBuffer(initial_target_ms=30.0, preroll_max_ms=500.0)
    # Active user speech frames retained in pre-roll ring
    u1 = _pcm_ms(40, 0x11)
    u2 = _pcm_ms(40, 0x22)
    buf.push_user_pcm(u1)
    buf.push_user_pcm(u2)
    assert buf.preroll_ms == 80.0

    # Queue 120ms of agent TTS playback packets
    for seq in range(1, 7):
        buf.push(_pcm_ms(20, seq), seq=seq)
    assert buf.buffered_ms == 120.0

    # Flush queued playback in <20ms without touching active user utterance!
    res = buf.flush(reason="barge_in")
    assert res["flush_ms"] < 20.0
    assert res["dropped_packets"] == 6
    assert res["dropped_ms"] == 120.0
    assert buf.buffered_ms == 0.0
    assert buf.flush_generation == 1
    assert buf.snapshot_preroll() == u1 + u2

    # Stale sequence <= max flushed seq (6) is dropped after flush; seq 7 accepted.
    assert buf.push(_pcm_ms(20, 0x55), seq=5) is False
    assert buf.push(_pcm_ms(20, 0x77), seq=7) is True


def test_pcm16_to_wav_produces_valid_24khz_mono_wav():
    pcm = _pcm_ms(50, 0x05)
    assert pcm_duration_ms(pcm) == 50.0
    wav_data = pcm16_to_wav(pcm, sample_rate=PCM24K_RATE)
    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.readframes(wf.getnframes()) == pcm
