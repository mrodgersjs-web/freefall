"""Wave 14 tests: Background Parallel Worker Pool (`src/freefall/tasks/workers.py`),
Session + LiveAgent `task(op='delegate')` wiring, non-hijacking CDP tab & Private-mode
app isolation, per-task step budgets, cooperative cancellation, and concise HUD/voice
completion notifications.
"""

from __future__ import annotations

import asyncio
from typing import Any

from freefall.config import Config
from freefall.live.agent import LiveAgent
from freefall.live.base import LiveEvent
from freefall.live.resolve import Resolver
from freefall.server.session import Session
from freefall.tasks import (
    BackgroundWorkerPool,
    WorkerContext,
    WorkerRecord,
    format_completion_notice,
)
from freefall.types import Frame


def test_two_delegated_workers_execute_in_parallel_on_isolated_tabs():
    async def run():
        started = {"count": 0}
        both_in_flight = asyncio.Event()
        released_tabs: list[str] = []
        completions: list[WorkerRecord] = []

        async def parallel_runner(ctx: WorkerContext) -> str:
            await ctx.consume_step("step-1", tab_id=ctx.tab_id)
            started["count"] += 1
            if started["count"] == 2:
                both_in_flight.set()
            # Only unblocks if BOTH workers truly run concurrently!
            async with asyncio.timeout(2.0):
                await both_in_flight.wait()
            await ctx.consume_step("step-2", tab_id=ctx.tab_id)
            return f"finished {ctx.text} on {ctx.tab_id}"

        pool = BackgroundWorkerPool(
            max_concurrency=4,
            default_runner=parallel_runner,
            tab_releaser=lambda tid: released_tabs.append(tid),
            on_complete=lambda rec: completions.append(rec),
            foreground_tab_fn=lambda: "fg-active-tab",
        )

        w1 = await pool.delegate("export stripe invoices", task_id=101, isolation="cdp_tab", max_steps=5)
        w2 = await pool.delegate("check flight prices", task_id=102, isolation="cdp_tab", max_steps=5)

        assert w1.tab_id is not None and w2.tab_id is not None
        assert w1.tab_id != w2.tab_id
        assert "fg-active-tab" not in {w1.tab_id, w2.tab_id}

        await pool.wait_all(timeout_s=3.0)
        assert w1.status == "done" and w1.steps_used == 2
        assert w2.status == "done" and w2.steps_used == 2
        assert set(released_tabs) == {w1.tab_id, w2.tab_id}
        assert {r.worker_id for r in completions} == {w1.worker_id, w2.worker_id}
        assert pool.stats["completed"] == 2

    asyncio.run(run())


def test_workers_cannot_hijack_foreground_tab_or_cursor_and_support_private_app():
    async def run():
        async def cursor_hijacker(ctx: WorkerContext) -> str:
            await ctx.consume_step("move foreground cursor", touches_cursor=True)
            return "should never reach"

        async def tab_hijacker(ctx: WorkerContext) -> str:
            await ctx.consume_step("click user tab", tab_id="fg-user-tab")
            return "should never reach"

        async def private_app_runner(ctx: WorkerContext) -> str:
            assert ctx.isolation == "private_app"
            assert ctx.target_app == "Notes"
            assert ctx.tab_id is None
            assert ctx.cursor_allowed is False
            await ctx.consume_step("draft note in Private mode")
            return "Saved note in Notes"

        pool = BackgroundWorkerPool(foreground_tab_fn=lambda: "fg-user-tab")
        w_cursor = await pool.delegate("bad cursor move", isolation="cdp_tab", runner=cursor_hijacker)
        w_tab = await pool.delegate("bad tab click", isolation="cdp_tab", runner=tab_hijacker)
        w_priv = await pool.delegate(
            "summarize meeting in Notes",
            isolation="private_app",
            target_app="Notes",
            runner=private_app_runner,
        )

        await pool.wait_all(timeout_s=2.0)
        assert w_cursor.status == "failed" and "foreground cursor" in w_cursor.error
        assert w_tab.status == "failed" and "fg-user-tab" in w_tab.error
        assert pool.stats["cursor_hijack_blocked"] == 2
        assert w_priv.status == "done" and w_priv.summary == "Saved note in Notes"

    asyncio.run(run())


def test_worker_per_task_step_budget_and_independent_cancellation():
    async def run():
        notices: list[str] = []
        w1_gate = asyncio.Event()
        w2_done = asyncio.Event()

        async def runaway_runner(ctx: WorkerContext) -> str:
            for i in range(10):
                await ctx.consume_step(f"loop-{i}", tab_id=ctx.tab_id)
            return "unreachable"

        async def cancellable_runner(ctx: WorkerContext) -> str:
            await ctx.consume_step("init", tab_id=ctx.tab_id)
            w1_gate.set()
            while True:
                await asyncio.sleep(0.01)
                await ctx.consume_step("poll", tab_id=ctx.tab_id)

        async def healthy_runner(ctx: WorkerContext) -> str:
            await ctx.consume_step("work-1", tab_id=ctx.tab_id)
            await w2_done.wait()
            await ctx.consume_step("work-2", tab_id=ctx.tab_id)
            return "healthy finished"

        pool = BackgroundWorkerPool(on_complete=lambda r: notices.append(format_completion_notice(r)))

        # 1. Step budget enforced at exactly 3 steps
        w_budget = await pool.delegate("long scrape", task_id=1, max_steps=3, runner=runaway_runner)
        await pool.wait(w_budget.worker_id, timeout_s=2.0)
        assert w_budget.status == "budget_exceeded"
        assert w_budget.steps_used == 3
        assert pool.stats["budget_exceeded"] == 1
        assert any("step budget reached (3/3)" in n for n in notices)

        # 2. Cancel worker A cooperatively while worker B completes cleanly
        w_cancel = await pool.delegate("watch queue", task_id=2, max_steps=50, runner=cancellable_runner)
        w_ok = await pool.delegate("download report", task_id=3, max_steps=10, runner=healthy_runner)
        await w1_gate.wait()
        assert await pool.cancel(w_cancel.worker_id) is True
        w2_done.set()
        await pool.wait_all(timeout_s=2.0)

        assert w_cancel.status == "cancelled"
        assert w_ok.status == "done" and w_ok.summary == "healthy finished"
        assert any("#2 cancelled" in n for n in notices)
        assert any("#3 done (2 steps): healthy finished" in n for n in notices)

    asyncio.run(run())


class _FakeVoiceBackend:
    name = "gemini-live:gemini-live-1"
    model = "gemini-live-1"
    full_duplex = False
    text_turns = True

    def __init__(self):
        self.sent_texts: list[str] = []

    async def connect(self, system: str, tools) -> None:
        pass

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        pass

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        return True

    async def send_text(self, text: str) -> None:
        self.sent_texts.append(text)

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        pass

    async def close(self) -> None:
        pass


def test_session_and_live_agent_delegate_parallel_workers_while_user_keeps_talking():
    async def run():
        s = Session(Config(provider="fake:demo", decider="local"))
        emitted: list[tuple[str, dict[str, Any]]] = []

        async def _capture_emit(event: str, **payload: Any) -> None:
            emitted.append((event, payload))

        s.emit = _capture_emit  # type: ignore[method-assign]
        gate = asyncio.Event()

        async def slow_bg_runner(ctx: WorkerContext) -> str:
            await ctx.consume_step("fetch", tab_id=ctx.tab_id)
            await gate.wait()
            await ctx.consume_step("finish", tab_id=ctx.tab_id)
            return f"Done: {ctx.text}"

        s.workers.default_runner = slow_bg_runner
        backend = _FakeVoiceBackend()
        resolver = Resolver(ax_query=None, grounder=None, frame=s.ring.newest)
        agent = LiveAgent(s, backend, resolver, decider=None, speak=True)
        s.live = agent

        try:
            # Delegate two independent background workers via LiveAgent.tool_task(op="delegate")
            r1 = await agent.tool_task(
                op="delegate",
                text="check quarterly metrics",
                background=True,
                isolation="cdp_tab",
                max_steps=4,
            )
            r2 = await agent.tool_task(
                op="delegate",
                text="format release notes",
                background=True,
                isolation="private_app",
                target_app="TextEdit",
                max_steps=4,
            )
            assert r1["ok"] is True and r1["background"] is True and r1["isolation"] == "cdp_tab"
            assert r2["ok"] is True and r2["background"] is True and r2["isolation"] == "private_app"
            assert r1["worker_id"] != r2["worker_id"]
            assert s.job is None  # foreground planner turn stays completely free!

            # While both background workers are running, the user keeps talking & checking status seamlessly
            await agent._on_event(LiveEvent("transcript_in", text="What else is on my calendar?", final=True))
            status = await agent.tool_task(op="status")
            assert status["ok"] is True
            assert len(status["workers"]) == 2
            assert all(w["status"] == "running" for w in status["workers"])

            # Release both background workers -> concise independent HUD + voice completion notices fire
            gate.set()
            await s.workers.wait_all(timeout_s=2.0)

            completed_events = [p for ev, p in emitted if ev == "worker.completed"]
            live_notices = [p for ev, p in emitted if ev == "live.worker.notice"]
            assert len(completed_events) == 2
            assert len(live_notices) == 2
            assert len(backend.sent_texts) == 2
            assert any("check quarterly metrics" in txt for txt in backend.sent_texts)
            assert any("format release notes" in txt for txt in backend.sent_texts)
        finally:
            await s.close()

    asyncio.run(run())
