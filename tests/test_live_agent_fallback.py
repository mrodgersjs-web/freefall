"""Wave 17 tests: LiveAgent deterministic `audio_flush` on barge-in, full-duplex echo/ducking
guard during user VAD, and automatic fallback from `gemini-live-duplex-1` to local Whisper
(:18092) + Kokoro (:18093) with zero lost user utterances.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from typing import Any

import httpx

from freefall.audio.jitter import LocalVoiceFallback, PCM24K_BYTES_PER_MS
from freefall.live.agent import LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.resolve import Resolver
from freefall.types import Frame


class _Clock:
    def __init__(self, t: float = 5.0):
        self.t = t

    def now(self) -> float:
        return self.t


class _MockSession:
    def __init__(self):
        self.clock = _Clock(5.0)
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.media: list[tuple[int, bytes]] = []
        self.live: Any = None
        self.ring = type("_Ring", (), {"newest": lambda _s: Frame(b"\xff\xd8\xff\xd9", 1280, 720, 1, 5.0)})()

    @contextmanager
    def live_turn(self):
        yield True

    async def emit(self, event: str, **payload: Any) -> None:
        self.emitted.append((event, payload))

    async def emit_media(self, channel: int, data: bytes) -> None:
        self.media.append((channel, data))

    async def live_stop(self, *, disconnected: bool = False) -> None:
        pass


class _DuplexDroppingBackend:
    name = "gemini-duplex:gemini-live-duplex-1"
    model = "gemini-live-duplex-1"
    full_duplex = True

    def __init__(self, events_to_yield: list[LiveEvent] | None = None):
        self._closed = False
        self._events = list(events_to_yield or [])
        self._pending_tool_calls: dict[str, str] = {}

    async def connect(self, system: str, tools) -> None:
        pass

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        pass

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        return True

    async def send_text(self, text: str) -> None:
        pass

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        pass

    async def cancel_pending_tools(self, call_ids=None, *, reason: str = "user_pivot") -> list[str]:
        return []

    async def events(self):
        for ev in self._events:
            yield ev

    async def close(self) -> None:
        self._closed = True


def _pcm_ms(ms: int, fill: int = 0x10) -> bytes:
    return bytes([fill]) * (PCM24K_BYTES_PER_MS * ms)


def test_barge_in_emits_audio_flush_under_20ms_and_echo_guard_suppresses_tts_during_vad():
    async def run():
        s = _MockSession()
        backend = _DuplexDroppingBackend()
        resolver = Resolver(ax_query=None, grounder=None, frame=s.ring.newest)
        agent = LiveAgent(s, backend, resolver, decider=None, speak=True)

        # Retain user pre-roll + emit initial TTS playback chunk cleanly when user is silent
        user_pcm = _pcm_ms(60, 0x33)
        agent.feed_audio(user_pcm)
        await agent._on_event(LiveEvent("audio_out", audio=_pcm_ms(40, 0x01)))
        assert len(s.media) == 1

        # User VAD starts -> triggers full-duplex barge-in -> emits deterministic `audio_flush` (<20ms)
        await agent._on_event(LiveEvent("activity", active=True))
        flushes = [p for ev, p in s.emitted if ev == "audio_flush"]
        assert len(flushes) == 1
        assert flushes[0]["flush_ms"] < 20.0
        assert flushes[0]["preroll_retained_bytes"] == len(user_pcm)
        assert agent.metrics.audio_flushes == 1

        # While user VAD is active, incoming TTS audio_out MUST be suppressed by echo/ducking guard!
        before_media = len(s.media)
        await agent._on_event(LiveEvent("audio_out", audio=_pcm_ms(40, 0x02)))
        await agent._on_event(LiveEvent("audio_out", audio=_pcm_ms(40, 0x03)))
        assert len(s.media) == before_media
        assert agent.metrics.echo_suppressed_chunks == 2

        # Once user VAD ends, playback resumes normally
        await agent._on_event(LiveEvent("activity", active=False))
        await agent._on_event(LiveEvent("audio_out", audio=_pcm_ms(40, 0x04)))
        assert len(s.media) == before_media + 1

    asyncio.run(run())


def test_cloud_voice_drop_auto_falls_back_to_local_whisper_18092_and_kokoro_18093_zero_lost_utterances():
    seen_requests: list[str] = []
    kokoro_pcm = _pcm_ms(40, 0x5A)

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(str(request.url))
        if ":18092/v1/audio/transcriptions" in str(request.url):
            assert b"RIFF" in request.content and b"WAVE" in request.content
            return httpx.Response(200, json={"text": "open my invoice folder"})
        if ":18093/v1/audio/speech" in str(request.url):
            body = json.loads(request.content)
            assert body["response_format"] == "pcm"
            return httpx.Response(200, content=kokoro_pcm)
        return httpx.Response(404)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            fb = LocalVoiceFallback(
                asr_url="http://192.168.68.56:18092",
                tts_url="http://192.168.68.56:18093",
                http_client=client,
            )
            s = _MockSession()
            # Cloud voice drops immediately with `closed` event mid-utterance
            backend = _DuplexDroppingBackend(events_to_yield=[LiveEvent("closed")])
            resolver = Resolver(ax_query=None, grounder=None, frame=s.ring.newest)
            agent = LiveAgent(s, backend, resolver, decider=None, speak=True, local_voice_fallback=fb)
            s.live = agent

            # Buffer user PCM frame before cloud drop
            agent.feed_audio(_pcm_ms(100, 0x44))
            await agent._events()

            # Zero lost user utterances: Whisper :18092 recovered exact user transcript!
            assert agent._fallback_active is True
            assert agent.metrics.voice_fallback_transitions == 1
            assert agent.metrics.voice_fallback_utterances_recovered == 1
            fb_events = [p for ev, p in s.emitted if ev == "live.voice.fallback"]
            assert len(fb_events) == 1
            assert fb_events[0]["asr"] == "whisper:18092"
            assert fb_events[0]["tts"] == "kokoro:18093"
            assert fb_events[0]["recovered_text"] == "open my invoice folder"
            assert any(
                ev == "live.transcript" and p["role"] == "user" and p["text"] == "open my invoice folder" and p["final"]
                for ev, p in s.emitted
            )

            # Kokoro :18093 synthesizes local fallback reply onto media channel 3
            spoken = await agent.speak_local_fallback("Opening your invoice folder now.")
            assert spoken == kokoro_pcm
            assert s.media and s.media[-1] == (3, kokoro_pcm)
            assert any(":18092/" in u for u in seen_requests)
            assert any(":18093/" in u for u in seen_requests)

            summary = agent.summary()
            assert summary["voice_fallback_transitions"] == 1
            assert summary["voice_fallback_utterances_recovered"] == 1
            assert "jitter" in summary

    asyncio.run(run())
