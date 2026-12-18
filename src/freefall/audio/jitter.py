"""Low-latency 24kHz PCM streaming jitter buffer, pre-roll retention, and local Whisper/Kokoro fallback.

- 24kHz mono PCM16LE (`48 bytes/ms`) sequence-tracked playback buffer.
- Adaptive target depth strictly bounded in `[20.0, 80.0]` ms.
- Sub-20ms `flush()` clears queued output without dropping the user's pre-roll PCM ring.
- Seamless fallback to local LAN Whisper (`:18092`) + Kokoro (`:18093`) on cloud voice drop.
"""

from __future__ import annotations

import asyncio
import heapq
import io
import os
import time
import wave
from collections import deque
from dataclasses import dataclass
from typing import Any

import httpx

PCM24K_RATE = 24_000
PCM24K_BYTES_PER_SAMPLE = 2
PCM24K_BYTES_PER_MS = (PCM24K_RATE * PCM24K_BYTES_PER_SAMPLE) // 1000  # 48 bytes/ms

DEFAULT_LOCAL_ASR_URL = "http://192.168.68.56:18092"
DEFAULT_LOCAL_TTS_URL = "http://192.168.68.56:18093"


def pcm_duration_ms(pcm: bytes, sample_rate: int = PCM24K_RATE) -> float:
    if not pcm or sample_rate <= 0:
        return 0.0
    return (len(pcm) / (sample_rate * PCM24K_BYTES_PER_SAMPLE)) * 1000.0


def pcm16_to_wav(pcm: bytes, sample_rate: int = PCM24K_RATE) -> bytes:
    """Wrap raw mono PCM16LE bytes in a minimal WAV container using stdlib `wave`."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(PCM24K_BYTES_PER_SAMPLE)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


@dataclass(order=True, frozen=True, slots=True)
class PcmPacket:
    seq: int
    pcm: bytes
    arrival_t: float
    duration_ms: float


class StreamingJitterBuffer:
    """24kHz PCM streaming playback jitter buffer with sequence tracking and pre-roll user ring."""

    def __init__(
        self,
        *,
        sample_rate: int = PCM24K_RATE,
        min_target_ms: float = 20.0,
        max_target_ms: float = 80.0,
        initial_target_ms: float = 30.0,
        preroll_max_ms: float = 1500.0,
    ):
        self.sample_rate = int(sample_rate)
        self.min_target_ms = max(20.0, float(min_target_ms))
        self.max_target_ms = min(80.0, max(self.min_target_ms, float(max_target_ms)))
        self.target_ms = min(self.max_target_ms, max(self.min_target_ms, float(initial_target_ms)))
        self.preroll_max_bytes = max(PCM24K_BYTES_PER_MS * 100, int(round((preroll_max_ms / 1000.0) * self.sample_rate * 2)))

        self._heap: list[PcmPacket] = []
        self._seen_seqs: set[int] = set()
        self._next_auto_seq: int = 1
        self._min_accepted_seq: int = 0
        self._last_arrival_t: float | None = None
        self._last_duration_ms: float = 20.0
        self._buffered_ms: float = 0.0
        self.jitter_ms: float = 0.0
        self.flush_generation: int = 0
        self.last_flush_ms: float = 0.0
        self.max_flush_ms: float = 0.0

        # Pre-roll user mic ring retained across playback flushes and cloud drops.
        self._preroll: deque[bytes] = deque()
        self._preroll_bytes: int = 0

        self.stats: dict[str, int] = {
            "packets_in": 0,
            "packets_out": 0,
            "packets_dropped": 0,
            "flushes": 0,
            "underruns": 0,
        }

    @property
    def buffered_ms(self) -> float:
        return round(self._buffered_ms, 2)

    @property
    def preroll_ms(self) -> float:
        return round(pcm_duration_ms(b"\x00" * self._preroll_bytes, self.sample_rate), 2)

    def push_user_pcm(self, pcm: bytes) -> None:
        """Retain recent user microphone PCM in the bounded pre-roll ring."""
        if not pcm:
            return
        self._preroll.append(pcm)
        self._preroll_bytes += len(pcm)
        while self._preroll_bytes > self.preroll_max_bytes and self._preroll:
            dropped = self._preroll.popleft()
            self._preroll_bytes -= len(dropped)

    def snapshot_preroll(self, *, clear: bool = False) -> bytes:
        """Return retained user PCM utterance bytes without losing audio on barge-in or fallback."""
        data = b"".join(self._preroll)
        if clear:
            self._preroll.clear()
            self._preroll_bytes = 0
        return data

    def push(self, pcm: bytes, *, seq: int | None = None, now: float | None = None) -> bool:
        """Enqueue a 24kHz playback PCM packet with sequence tracking and adaptive jitter target."""
        if not pcm:
            return False
        t_now = time.perf_counter() if now is None else float(now)
        if seq is None:
            pkt_seq = self._next_auto_seq
            self._next_auto_seq += 1
        else:
            pkt_seq = int(seq)
            if pkt_seq >= self._next_auto_seq:
                self._next_auto_seq = pkt_seq + 1

        if pkt_seq <= self._min_accepted_seq or pkt_seq in self._seen_seqs:
            self.stats["packets_dropped"] += 1
            return False

        dur_ms = pcm_duration_ms(pcm, self.sample_rate)
        if self._last_arrival_t is not None:
            inter_ms = max(0.0, (t_now - self._last_arrival_t) * 1000.0)
            deviation = abs(inter_ms - self._last_duration_ms)
            # RFC 3550-style EWMA jitter update (alpha = 1/8), clamped to [20, 80] ms target.
            self.jitter_ms = round(self.jitter_ms + (deviation - self.jitter_ms) / 8.0, 2)
            raw_target = self.min_target_ms + self.jitter_ms * 1.5
            self.target_ms = round(min(self.max_target_ms, max(self.min_target_ms, raw_target)), 2)
        self._last_arrival_t = t_now
        self._last_duration_ms = max(5.0, dur_ms)

        pkt = PcmPacket(seq=pkt_seq, pcm=pcm, arrival_t=t_now, duration_ms=dur_ms)
        heapq.heappush(self._heap, pkt)
        self._seen_seqs.add(pkt_seq)
        self._buffered_ms += dur_ms
        self.stats["packets_in"] += 1
        return True

    def ready(self) -> bool:
        return self._buffered_ms >= self.target_ms and bool(self._heap)

    def pop(self, *, force: bool = False) -> PcmPacket | None:
        """Pop the next in-sequence playback packet once adaptive target depth is met."""
        if not self._heap:
            self.stats["underruns"] += 1
            return None
        if not force and self._buffered_ms < self.target_ms:
            return None
        pkt = heapq.heappop(self._heap)
        self._seen_seqs.discard(pkt.seq)
        self._buffered_ms = max(0.0, self._buffered_ms - pkt.duration_ms)
        self.stats["packets_out"] += 1
        return pkt

    def drain_ready(self, *, force: bool = False) -> list[bytes]:
        out: list[bytes] = []
        if not self._heap:
            return out
        if not force and self._buffered_ms < self.target_ms:
            return out
        while self._heap:
            pkt = heapq.heappop(self._heap)
            self._seen_seqs.discard(pkt.seq)
            self._buffered_ms = max(0.0, self._buffered_ms - pkt.duration_ms)
            self.stats["packets_out"] += 1
            out.append(pkt.pcm)
        return out

    def flush(self, *, reason: str = "barge_in") -> dict[str, Any]:
        """Flush queued playback output in <20ms while preserving the active user pre-roll utterance."""
        t0 = time.perf_counter()
        dropped_packets = len(self._heap)
        dropped_ms = round(self._buffered_ms, 2)
        if self._heap:
            max_seq = max(p.seq for p in self._heap)
            self._min_accepted_seq = max(self._min_accepted_seq, max_seq)
        self._heap.clear()
        self._seen_seqs.clear()
        self._buffered_ms = 0.0
        self._last_arrival_t = None
        self.flush_generation += 1
        self.stats["flushes"] += 1
        self.stats["packets_dropped"] += dropped_packets
        flush_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.last_flush_ms = flush_ms
        self.max_flush_ms = max(self.max_flush_ms, flush_ms)
        return {
            "generation": self.flush_generation,
            "reason": reason,
            "dropped_packets": dropped_packets,
            "dropped_ms": dropped_ms,
            "flush_ms": flush_ms,
            "preroll_retained_bytes": self._preroll_bytes,
        }

    def telemetry(self) -> dict[str, Any]:
        return {
            "buffered_ms": self.buffered_ms,
            "target_ms": self.target_ms,
            "jitter_ms": self.jitter_ms,
            "preroll_ms": self.preroll_ms,
            "flush_generation": self.flush_generation,
            "last_flush_ms": self.last_flush_ms,
            "max_flush_ms": self.max_flush_ms,
            **self.stats,
        }


class LocalVoiceFallback:
    """Automatic local LAN voice fallback: Whisper (:18092) ASR + Kokoro (:18093) TTS."""

    def __init__(
        self,
        *,
        asr_url: str | None = None,
        tts_url: str | None = None,
        asr_model: str = "whisper-1",
        tts_model: str = "kokoro",
        tts_voice: str = "af_heart",
        timeout_s: float = 4.0,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.asr_url = (asr_url or os.environ.get("FREEFALL_LOCAL_ASR_URL") or DEFAULT_LOCAL_ASR_URL).rstrip("/")
        self.tts_url = (tts_url or os.environ.get("FREEFALL_LOCAL_TTS_URL") or DEFAULT_LOCAL_TTS_URL).rstrip("/")
        self.asr_model = asr_model
        self.tts_model = tts_model
        self.tts_voice = tts_voice
        self.timeout_s = float(timeout_s)
        self.http_client = http_client
        self.active = False
        self.transitions = 0
        self.utterances_recovered = 0
        self.last_transition_ms = 0.0

    async def transcribe(self, pcm: bytes, *, sample_rate: int = PCM24K_RATE) -> str:
        """Transcribe buffered 24kHz PCM via local Whisper (:18092) without cloud spend."""
        if not pcm:
            return ""
        wav_bytes = pcm16_to_wav(pcm, sample_rate=sample_rate)
        url = f"{self.asr_url}/v1/audio/transcriptions"
        files = {"file": ("utterance.wav", wav_bytes, "audio/wav")}
        data = {"model": self.asr_model}

        async def _post(http: httpx.AsyncClient) -> str:
            async with asyncio.timeout(self.timeout_s):
                r = await http.post(url, files=files, data=data)
                r.raise_for_status()
                ctype = (r.headers.get("content-type") or "").lower()
                if "json" in ctype:
                    payload = r.json()
                    return str(payload.get("text") or "").strip()
                return r.text.strip()

        if self.http_client is not None:
            return await _post(self.http_client)
        async with httpx.AsyncClient(timeout=self.timeout_s, trust_env=False) as http:
            return await _post(http)

    async def synthesize(self, text: str, *, voice: str | None = None) -> bytes:
        """Synthesize 24kHz PCM speech via local Kokoro (:18093) without cloud spend."""
        clean = (text or "").strip()
        if not clean:
            return b""
        url = f"{self.tts_url}/v1/audio/speech"
        payload = {
            "model": self.tts_model,
            "voice": voice or self.tts_voice,
            "input": clean,
            "response_format": "pcm",
        }

        async def _post(http: httpx.AsyncClient) -> bytes:
            async with asyncio.timeout(self.timeout_s):
                r = await http.post(url, json=payload)
                r.raise_for_status()
                return r.content

        if self.http_client is not None:
            return await _post(self.http_client)
        async with httpx.AsyncClient(timeout=self.timeout_s, trust_env=False) as http:
            return await _post(http)
