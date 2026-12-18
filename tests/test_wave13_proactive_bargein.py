"""Wave 13 tests: Proactive Google Live barge-in, non-teardown <50ms `cancel_pending_tools()`,
spoken `Are you sure? -> Yes/No` confirmation micro-turns via `gemini-decision-2` / `jev`
predicate, and live acoustic + turn-latency telemetry counters.
"""

from __future__ import annotations

import asyncio
import json
import struct
from contextlib import contextmanager
from typing import Any

from freefall.decide.base import Answer
from freefall.live.agent import LiveAgent, is_pivot_command
from freefall.live.base import LiveEvent
from freefall.live.gemini import GeminiLiveBackend
from freefall.live.interactions import GeminiInteractionsBackend
from freefall.live.resolve import Resolver
from freefall.types import Frame


class _Clock:
    def __init__(self, t: float = 10.0):
        self.t = t

    def now(self) -> float:
        return self.t


class _MockSession:
    def __init__(self):
        self.clock = _Clock(10.0)
        self.emitted: list[tuple[str, dict[str, Any]]] = []
        self.media: list[tuple[int, bytes]] = []
        self.pending: dict[str, asyncio.Future] = {}
        self.active_confirm: tuple[str, str] | None = None
        self.executed_lines: list[str] = []
        self.ring = type("_Ring", (), {"newest": lambda _s: Frame(b"\xff\xd8\xff\xd9", 1280, 720, 1, 10.0)})()
        self._line_started = asyncio.Event()
        self._release_line = asyncio.Event()

    @contextmanager
    def live_turn(self):
        yield True

    def resolve(self, key: str, value: Any) -> None:
        fut = self.pending.get(key)
        if fut is not None and not fut.done():
            fut.set_result(value)

    async def emit(self, event: str, **payload: Any) -> None:
        self.emitted.append((event, payload))

    async def emit_media(self, channel: int, data: bytes) -> None:
        self.media.append((channel, data))

    async def live_act(self, lines: list[str]) -> list[str]:
        self.executed_lines.append(lines[0])
        self._line_started.set()
        await self._release_line.wait()
        return [f"{lines[0]} (ok)"]

    async def stop(self) -> None:
        pass


class _NonTeardownBackend:
    name = "gemini-duplex:gemini-live-duplex-1"
    model = "gemini-live-duplex-1"
    full_duplex = True

    def __init__(self):
        self._closed = False
        self.close_calls = 0
        self.tool_results: list[tuple[str, str, dict[str, Any]]] = []
        self.cancel_calls: list[tuple[list[str] | None, str]] = []
        self.audio_sent: list[bytes] = []
        self._pending_tool_calls: dict[str, str] = {}

    async def connect(self, system: str, tools) -> None:
        pass

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        self.audio_sent.append(pcm)

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        return True

    async def send_text(self, text: str) -> None:
        pass

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        self._pending_tool_calls.pop(call_id, None)
        self.tool_results.append((call_id, name, result))

    async def cancel_pending_tools(self, call_ids=None, *, reason: str = "user_pivot") -> list[str]:
        ids = list(call_ids) if call_ids is not None else list(self._pending_tool_calls.keys())
        for cid in ids:
            self._pending_tool_calls.pop(cid, None)
        self.cancel_calls.append((ids, reason))
        return ids

    async def close(self) -> None:
        self._closed = True
        self.close_calls += 1


class _PredicateDecider:
    def __init__(self, probs: dict[str, float]):
        self.probs = probs
        self.calls: list[dict[str, Any]] = []

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        self.calls.append({"questions": questions, "text": text, "state": state})
        low = text.strip().lower()
        p = 0.5
        for key, val in self.probs.items():
            if key in low:
                p = val
                break
        return [Answer(name=questions[0].name, kind="predicate", probability=p)]


def test_pivot_keyword_detection():
    assert is_pivot_command("wait, click the second one") == "wait"
    assert is_pivot_command("actually choose nonstop") == "actually"
    assert is_pivot_command("no, cancel that") == "no"
    assert is_pivot_command("cancel it right now") == "cancel"
    assert is_pivot_command("choose the cheaper flight") == "choose"
    assert is_pivot_command("open calendar and book lunch") is None


def test_proactive_barge_in_cancels_inflight_and_queued_tools_under_50ms_without_teardown():
    async def run():
        s = _MockSession()
        backend = _NonTeardownBackend()
        resolver = Resolver(ax_query=None, grounder=None, frame=s.ring.newest)
        agent = LiveAgent(s, backend, resolver, decider=None, speak=True)

        # Start a multi-line act batch where line 1 is in flight and lines 2..3 are queued.
        backend._pending_tool_calls["call-1"] = "act"
        await agent._on_event(
            LiveEvent(
                "tool_call",
                call_id="call-1",
                name="act",
                args={"lines": ['type "first"', 'type "second"', 'type "third"']},
            )
        )
        await s._line_started.wait()
        assert s.executed_lines == ['type "first"']

        # User speaks a proactive pivot mid-execution (partial transcript).
        agent.playing_until = s.clock.now() + 2.0
        agent.agent_text = "Typing the first item now..."
        await agent._on_event(LiveEvent("transcript_in", text="wait, click the second one", final=False))

        # Allow any released coroutine to settle; queued lines 2 and 3 must NEVER execute.
        s._release_line.set()
        await asyncio.sleep(0.01)

        assert s.executed_lines == ['type "first"']
        assert backend.close_calls == 0
        assert backend._closed is False
        assert len(backend.cancel_calls) >= 1
        assert agent.metrics.barge_in_detections >= 1
        assert agent.metrics.barge_in_cancels >= 1
        assert agent.metrics.socket_continuities >= 1
        assert agent.metrics.socket_teardowns == 0
        assert agent.metrics.cancel_latencies_ms
        assert max(agent.metrics.cancel_latencies_ms) < 50.0
        # Playback interrupted cleanly
        assert any(ev == "live.activity" and p.get("interrupted") is True for ev, p in s.emitted)

    asyncio.run(run())


def test_backend_cancel_pending_tools_preserves_live_socket_on_interactions_and_gemini():
    async def run():
        # 1. GeminiInteractionsBackend (`interactions.py`)
        sent_interactions: list[dict[str, Any]] = []

        class _FakeWS:
            closed = False

            async def send(self, payload: str) -> None:
                sent_interactions.append(json.loads(payload))

            async def close(self) -> None:
                self.closed = True

        ib = GeminiInteractionsBackend(api_key="test-key", model="gemini-live-duplex-1")
        ws = _FakeWS()
        ib._ws = ws
        ib._closed = False
        # Track one live call + one buffered unyielded call in _pending
        ev1 = ib._map({"event_type": "function_call", "call_id": "fc-live", "name": "act", "arguments": {}}, {})
        assert ev1 and ev1[0].call_id == "fc-live"
        ib._pending.append({"event_type": "function_call", "call_id": "fc-queued", "name": "find", "arguments": {}})

        cancelled = await ib.cancel_pending_tools(reason="pivot:actually")
        assert set(cancelled) == {"fc-live", "fc-queued"}
        assert ib._pending == []
        assert ib._pending_tool_calls == {}
        assert ws.closed is False and ib._closed is False  # zero socket teardown!
        assert ib.socket_preserved_cancels == 1
        assert any(m.get("event_type") == "function_result" and m.get("call_id") == "fc-live" and m.get("is_error") for m in sent_interactions)

        # 2. GeminiLiveBackend (`gemini.py`)
        sent_gemini: list[list[dict[str, Any]]] = []

        class _FakeGeminiSession:
            closed = False

            async def send_tool_response(self, responses: list[dict[str, Any]]) -> None:
                sent_gemini.append(responses)

            async def close(self) -> None:
                self.closed = True

        gb = GeminiLiveBackend(api_key="test-key", model="gemini-4-live")
        gs = _FakeGeminiSession()
        gb.session = gs
        gb._pending_tool_calls["g-1"] = "act"
        gb._pending_tool_calls["g-2"] = "check"

        g_cancelled = await gb.cancel_pending_tools(reason="pivot:cancel")
        assert set(g_cancelled) == {"g-1", "g-2"}
        assert gb._pending_tool_calls == {}
        assert gs.closed is False  # zero socket teardown!
        assert gb.socket_preserved_cancels == 1
        assert len(sent_gemini) == 1
        assert {r["id"] for r in sent_gemini[0]} == {"g-1", "g-2"}
        assert all(r["response"]["cancelled"] is True for r in sent_gemini[0])

    asyncio.run(run())


def test_spoken_confirmation_micro_turn_via_gemini_decision_predicate():
    async def run():
        s = _MockSession()
        backend = _NonTeardownBackend()
        resolver = Resolver(ax_query=None, grounder=None, frame=s.ring.newest)
        decider = _PredicateDecider({"yes": 0.96, "no": 0.04, "maybe": 0.50})
        agent = LiveAgent(s, backend, resolver, decider=decider, visual_decider=decider, speak=True)

        # Case 1: Spoken "yes" approves pending confirmation without mouse click or tool teardown
        fut_yes = asyncio.get_running_loop().create_future()
        s.pending["cfm-yes"] = fut_yes
        s.active_confirm = ("cfm-yes", "click Delete Invoice")
        await agent._on_event(LiveEvent("transcript_in", text="Yes, go ahead", final=True))
        assert fut_yes.done() and fut_yes.result() is True
        assert s.active_confirm is None
        assert agent.metrics.confirm_approved == 1
        assert agent.metrics.confirm_micro_turns == 1
        assert decider.calls[-1]["questions"][0].kind == "predicate"
        assert any(ev == "live.confirm.resolved" and p["approved"] is True for ev, p in s.emitted)

        # Case 2: Spoken "no" denies pending confirmation cleanly
        fut_no = asyncio.get_running_loop().create_future()
        s.pending["cfm-no"] = fut_no
        s.active_confirm = ("cfm-no", "send email")
        await agent._on_event(LiveEvent("transcript_in", text="No", final=False))
        assert fut_no.done() and fut_no.result() is False
        assert agent.metrics.confirm_denied == 1
        assert backend.close_calls == 0

        # Case 3: Ambiguous utterance ("maybe") fails closed and leaves confirmation pending
        fut_ambig = asyncio.get_running_loop().create_future()
        s.pending["cfm-ambig"] = fut_ambig
        s.active_confirm = ("cfm-ambig", "transfer funds")
        await agent._on_event(LiveEvent("transcript_in", text="maybe later", final=True))
        assert not fut_ambig.done()
        assert s.active_confirm == ("cfm-ambig", "transfer funds")

    asyncio.run(run())


def test_acoustic_and_turn_latency_telemetry_counters_in_summary():
    async def run():
        s = _MockSession()
        backend = _NonTeardownBackend()
        resolver = Resolver(ax_query=None, grounder=None, frame=s.ring.newest)
        agent = LiveAgent(s, backend, resolver, decider=None, speak=True)
        agent.metrics.started_t = s.clock.now()

        # Voiced PCM frame counted by _audio pump
        loud_pcm = struct.pack("<240h", *([8000] * 240))
        agent.feed_audio(loud_pcm)
        agent.audio_q.put_nowait(None)
        await agent._audio()
        assert agent.metrics.acoustic_voiced_frames == 1

        # User speech start -> end -> agent response measures turn latency
        await agent._on_event(LiveEvent("activity", active=True))
        s.clock.t += 0.5
        await agent._on_event(LiveEvent("activity", active=False))
        s.clock.t += 0.142  # 142ms model turnaround
        await agent._on_event(LiveEvent("transcript_out", text="Sure, clicking nonstop."))

        # Direct pivot cancel records cancel latency + socket continuity
        res = await agent.cancel_pending_tools(reason="pivot:choose")
        assert res["socket_preserved"] is True and res["cancel_ms"] < 50.0

        summary = agent.summary()
        assert summary["acoustic_vad_starts"] == 1
        assert summary["acoustic_voiced_frames"] == 1
        assert summary["turn_latency_p50_ms"] == 142.0
        assert summary["barge_in_detections"] >= 1
        assert summary["pivot_cancels"] >= 1
        assert summary["cancel_latency_p50_ms"] is not None and summary["cancel_latency_p50_ms"] < 50.0
        assert summary["socket_continuities"] >= 1
        assert summary["socket_teardowns"] == 0

    asyncio.run(run())
