"""Wave 4 tests: speculative transcript_in pre-warming, google-jev multimodal 0-output-token
LiveAgent.check/visual_confirm with jev -> rig-edge failover, and hardened gemini-live-duplex-1
session resumption + barge-in tool cancellation.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
from websockets.asyncio.server import serve

from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.base import Answer, MalformedDecision
from freefall.decide.cascade import CascadeDecider
from freefall.live.agent import BARGED_IN, LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.fake import FakeLiveBackend
from freefall.live.interactions import GeminiInteractionsBackend
from freefall.live.jev_browser import BrowserSnapshot, NodeHandle
from freefall.live.resolve import Resolver
from freefall.providers.base import ProviderError
from freefall.types import Frame


def _frame(seq: int = 1) -> Frame:
    return Frame(b"\xff\xd8\xff\xd9", 1280, 720, float(seq), seq=seq, changed=True)


class _DummySession:
    def __init__(self):
        self.ring = FrameRing()
        self.ring.push(_frame(1))
        self.clock = SessionClock()
        self.emitted: list[tuple[str, dict]] = []
        self.live = None
        self.stopped = False

    async def emit(self, kind: str, **data):
        self.emitted.append((kind, data))

    async def emit_media(self, channel: int, data: bytes):
        pass

    def live_turn(self):
        return nullcontext(True)

    async def live_act(self, lines):
        return [f"{l} (ok)" for l in lines]

    async def stop(self):
        self.stopped = True


class _CountingBrowser:
    def __init__(self, snap: BrowserSnapshot):
        self.snap = snap
        self.observe_calls = 0
        self.transport = "cdp_ws"

    @property
    def last_snapshot(self):
        return self.snap

    async def observe(self, *, force: bool = False):
        self.observe_calls += 1
        return self.snap

    async def verify_and_hit_test(self, dom_node: int, expected_guard=None):
        return 200, 100

    async def close(self):
        pass


class _StageDecider:
    def __init__(self, name: str, *, text_only: bool = False, prob: float = 0.91, fail: Exception | None = None):
        self.name = name
        self.text_only = text_only
        self.prob = prob
        self.fail = fail
        self.output_tokens = 0
        self.calls: list[dict[str, Any]] = []

    async def decide(self, questions, *, text="", images=(), state=None):
        self.calls.append({"questions": questions, "images": list(images), "state": state})
        if self.fail is not None:
            raise self.fail
        return [
            Answer(q.name, "predicate", probability=self.prob, confidence=0.95, backend=self.name)
            for q in questions
        ]


# ------------------------------------------------------------------ 1. Speculative transcript_in pre-warming
def test_transcript_in_partial_speech_prewarms_cdp_and_ax_throttled():
    handle = NodeHandle(dom_node=5, role="button", label="Checkout", kind="click", x=200, y=100, w=80, h=30)
    snap = BrowserSnapshot(
        url="https://shop.local",
        title="Cart",
        text="Checkout",
        viewport={"w": 1280, "h": 720},
        elements=[handle.as_candidate()],
        guards={"5": [5, "button", "Checkout"]},
        handles=[handle],
    )
    browser = _CountingBrowser(snap)
    ax_calls = {"n": 0}

    async def ax_query():
        ax_calls["n"] += 1
        return [{"role": "AXButton", "title": "Back", "x": 10, "y": 10, "w": 40, "h": 20}]

    async def scenario():
        sess = _DummySession()
        resolver = Resolver(ax_query=ax_query, grounder=None, frame=sess.ring.newest, browser=browser)
        agent = LiveAgent(sess, FakeLiveBackend(), resolver, decider=None, prewarm_interval_s=0.35)

        # Rapid burst of 3 partial transcript chunks -> throttled to ONE speculative pre-warm!
        await agent._on_event(LiveEvent("transcript_in", text="click ", final=False))
        await agent._on_event(LiveEvent("transcript_in", text="the ", final=False))
        await agent._on_event(LiveEvent("transcript_in", text="check", final=False))
        if agent._prewarm_task is not None:
            await agent._prewarm_task

        assert agent.metrics.prewarms == 1
        assert resolver.stats["prewarms"] == 1
        assert browser.observe_calls == 1
        assert ax_calls["n"] == 1

        # Final transcript does NOT re-trigger prewarm; find() reuses the hot pre-warmed AX cache!
        await agent._on_event(LiveEvent("transcript_in", text="click the Back button", final=True))
        found = await resolver.find("Back button")
        assert found is not None and found.via == "ax"
        assert ax_calls["n"] == 1  # consumed pre-warmed AX without a second IPC round-trip!

    asyncio.run(scenario())


# ------------------------------------------------------------------ 2. google-jev / gemini-decision-2 visual confirmation & failover
def test_live_check_and_visual_confirm_route_google_jev_zero_output_tokens_and_failover():
    handle = NodeHandle(dom_node=1, role="button", label="Paid", x=100, y=100, w=60, h=20)
    snap = BrowserSnapshot(url="https://app.local/done", title="Order Confirmed", text="Receipt #42", viewport={}, elements=[], handles=[handle])
    browser = _CountingBrowser(snap)

    async def scenario():
        sess = _DummySession()
        resolver = Resolver(ax_query=None, grounder=None, frame=sess.ring.newest, browser=browser)

        # Happy path: gemini-decision-2 multimodal with 0 output tokens
        g2 = _StageDecider("gemini-decision:gemini-decision-2", text_only=False, prob=0.94)
        jev = _StageDecider("typesafe:jev-latest", text_only=True, prob=0.80)
        edge = _StageDecider("rig-edge:auto", text_only=True, prob=0.75)
        cas = CascadeDecider([("gemini-decision:gemini-decision-2", g2), ("jev:jev-latest", jev), ("rig-edge:auto", edge)])
        agent = LiveAgent(sess, FakeLiveBackend(), resolver, decider=cas)

        res = await agent.tool_check("Is the order confirmed?")
        assert res["ok"] is True and res["answer"] == "yes" and res["probability"] == 0.94
        assert res["backend"] == "gemini-decision:gemini-decision-2"
        assert res["output_tokens"] == 0
        assert len(g2.calls) == 1 and len(g2.calls[0]["images"]) == 1
        assert g2.calls[0]["state"]["page"]["title"] == "Order Confirmed"
        assert len(jev.calls) == 0 and len(edge.calls) == 0

        # Failover 1: gemini-decision-2 fails (ProviderError) -> instant failover to jev
        g2_down = _StageDecider("gemini-decision:gemini-decision-2", fail=ProviderError("HTTP 503"))
        jev_ok = _StageDecider("typesafe:jev-latest", text_only=True, prob=0.88)
        edge_bk = _StageDecider("rig-edge:auto", text_only=True, prob=0.70)
        cas_f1 = CascadeDecider([("gemini-decision:gemini-decision-2", g2_down), ("jev:jev-latest", jev_ok), ("rig-edge:auto", edge_bk)])
        agent_f1 = LiveAgent(sess, FakeLiveBackend(), resolver, decider=cas_f1)
        res_f1 = await agent_f1.visual_confirm("Did the receipt load?", wait_after_act=False)
        assert res_f1["ok"] is True and res_f1["backend"] == "typesafe:jev-latest" and cas_f1.stats["failovers"] == 1

        # Failover 2: gemini-decision-2 + jev both fail -> instant failover to rig-edge:auto
        jev_down = _StageDecider("typesafe:jev-latest", text_only=True, fail=RuntimeError("timeout"))
        edge_ok = _StageDecider("rig-edge:auto", text_only=True, prob=0.82)
        cas_f2 = CascadeDecider([("gemini-decision:gemini-decision-2", g2_down), ("jev:jev-latest", jev_down), ("rig-edge:auto", edge_ok)])
        agent_f2 = LiveAgent(sess, FakeLiveBackend(), resolver, decider=cas_f2)
        res_f2 = await agent_f2.visual_confirm("Did the receipt load?", wait_after_act=False)
        assert res_f2["ok"] is True and res_f2["backend"] == "rig-edge:auto" and cas_f2.stats["failovers"] == 1

        # Fail-closed: MalformedDecision from gemini-decision-2 NEVER downgrades!
        g2_blocked = _StageDecider("gemini-decision:gemini-decision-2", fail=MalformedDecision("blocked"))
        cas_bad = CascadeDecider([("gemini-decision:gemini-decision-2", g2_blocked), ("rig-edge:auto", edge_ok)])
        agent_bad = LiveAgent(sess, FakeLiveBackend(), resolver, decider=cas_bad)
        with pytest.raises(MalformedDecision):
            await agent_bad.visual_confirm("Check", wait_after_act=False)

    asyncio.run(scenario())


# ------------------------------------------------------------------ 3. Hardened gemini-live-duplex-1 session resumption & barge-in cancellation
def test_gemini_duplex_proactive_resumption_and_retry_over_loopback_ws():
    seen_events: list[dict[str, Any]] = []
    conn_count = {"n": 0}

    async def ws_handler(ws):
        conn_count["n"] += 1
        leg = conn_count["n"]
        first = json.loads(await ws.recv())
        seen_events.append(first)
        if leg == 1:
            assert first["event_type"] == "interaction.create"
            await ws.send(json.dumps({"event_type": "interaction.created", "interaction_id": "ix_42"}))
            await ws.send(json.dumps({"event_type": "output.transcript.start", "transcript_id": "t1", "source": "user"}))
            await ws.send(json.dumps({"event_type": "output.transcript.delta", "transcript_id": "t1", "source": "user", "text": "stale partial"}))
            # Ask client to reconnect proactively
            await ws.send(json.dumps({"event_type": "interaction.requires_reconnection", "interaction_id": "ix_42"}))
            await asyncio.sleep(0.05)
        elif leg == 2:
            # Simulate a transient failure on the first resume attempt
            assert first["event_type"] == "interaction.connect" and first["id"] == "ix_42"
            await ws.close(code=1011, reason="transient")
        else:
            # Second resume attempt succeeds and sends function_call_cancellation + resumed transcript
            assert first["event_type"] == "interaction.connect" and first["id"] == "ix_42"
            await ws.send(json.dumps({"event_type": "interaction.connected", "interaction_id": "ix_42"}))
            await ws.send(json.dumps({"event_type": "function_call_cancellation", "ids": ["call_9"]}))
            await ws.send(json.dumps({"event_type": "output.transcript.start", "transcript_id": "t2", "source": "user"}))
            await ws.send(json.dumps({"event_type": "output.transcript.delta", "transcript_id": "t2", "source": "user", "text": "resumed ok"}))
            await ws.send(json.dumps({"event_type": "output.transcript.stop", "transcript_id": "t2", "source": "user"}))
            await ws.send(json.dumps({"event_type": "interaction.completed"}))

    async def scenario():
        async with serve(ws_handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            backend = GeminiInteractionsBackend(
                "gemini-live-duplex-1",
                api_key="test-key",
                base_url=f"ws://127.0.0.1:{port}/v1beta/interactions/live",
                max_reconnect_attempts=3,
                reconnect_backoff_s=0.01,
            )
            await backend.connect("sys", [])
            evts = [ev async for ev in backend.events()]
            await backend.close()

            assert backend.resumptions == 1
            assert backend.reconnects == 1
            assert conn_count["n"] == 3
            assert any(e.kind == "tool_cancel" and e.args == {"ids": ["call_9"]} for e in evts)
            finals = [e.text for e in evts if e.kind == "transcript_in" and e.final]
            assert finals == ["resumed ok"]  # stale partial from leg 1 was cleared on resume!

    asyncio.run(scenario())


def test_duplex_barge_in_cancels_inflight_tool_even_without_start_event():
    class _DuplexFake(FakeLiveBackend):
        full_duplex = True

        def __init__(self):
            super().__init__()
            self.recorded_results: list[tuple[str, str, dict]] = []

        async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
            self.recorded_results.append((call_id, name, result))

    async def scenario():
        sess = _DummySession()
        backend = _DuplexFake()
        agent = LiveAgent(sess, backend, resolver=None, decider=None)

        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow_act(lines=()):
            started.set()
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"ok": True}

        agent.tool_act = slow_act  # type: ignore[method-assign]

        # Launch a tool call, wait until it starts executing
        await agent._on_event(LiveEvent("tool_call", call_id="c_77", name="act", args={"lines": ['click @"Go"']}))
        await asyncio.wait_for(started.wait(), timeout=1.0)

        # User speaks via transcript_in directly (no preceding activity start, e.g. post-resumption) -> barge-in!
        await agent._on_event(LiveEvent("transcript_in", text="wait no", final=False))
        await asyncio.wait_for(cancelled.wait(), timeout=1.0)
        await asyncio.sleep(0.02)

        assert agent.metrics.barge_in_cancels == 1
        assert any(r[0] == "c_77" and r[2].get("error") == BARGED_IN for r in backend.recorded_results)

        # Late duplicate replay of the same call_id must never execute again!
        calls_before = len(backend.recorded_results)
        await agent._on_event(LiveEvent("tool_call", call_id="c_77", name="act", args={"lines": ['click @"Go"']}))
        assert agent.repeated_calls == 1
        assert len(backend.recorded_results) == calls_before + 1
        assert backend.recorded_results[-1][2]["error"] == BARGED_IN

    asyncio.run(scenario())
