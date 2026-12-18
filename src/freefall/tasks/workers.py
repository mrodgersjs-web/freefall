"""Background Parallel Worker Pool for non-interfering delegated execution.

Allows delegated tasks (`task(op='delegate')`) to run concurrently in isolated
background CDP browser tabs or Private-mode app sessions while the user keeps
working or talking in another window:
- Zero foreground cursor hijack (`cursor_allowed=False`, active tab protected).
- Strict per-task step budgets (`StepBudgetExceeded`) and wall-clock timeouts.
- Cooperative per-worker cancellation (`cancel(worker_id)` / `cancel_all()`).
- Concise HUD & voice completion notifications (`format_completion_notice`).
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..redact import redact

ISOLATION_MODES = ("auto", "cdp_tab", "private_app")


class StepBudgetExceeded(RuntimeError):
    """Raised when a background worker exhausts its per-task step budget."""

    def __init__(self, steps_used: int, max_steps: int):
        super().__init__(f"step budget reached ({steps_used}/{max_steps})")
        self.steps_used = steps_used
        self.max_steps = max_steps


class CursorHijackError(PermissionError):
    """Raised if a background worker attempts to move the foreground cursor or hijack the active tab."""


@dataclass(frozen=True, slots=True)
class WorkerBudget:
    max_steps: int = 20
    timeout_s: float = 180.0

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")


@dataclass
class WorkerContext:
    """Execution handle passed to a background worker runner."""

    worker_id: str
    task_id: int | None
    text: str
    isolation: str  # "cdp_tab" | "private_app"
    tab_id: str | None = None
    target_app: str | None = None
    foreground_tab_id: str | None = None
    budget: WorkerBudget = field(default_factory=WorkerBudget)
    cursor_allowed: bool = False  # invariant: background workers never touch OS pointer
    steps_used: int = 0
    step_log: list[str] = field(default_factory=list)
    cancelled_event: asyncio.Event = field(default_factory=asyncio.Event)

    def check_cancelled(self) -> None:
        if self.cancelled_event.is_set():
            raise asyncio.CancelledError(f"worker {self.worker_id} cancelled")

    def assert_no_cursor_hijack(
        self,
        op: str,
        *,
        tab_id: str | None = None,
        touches_cursor: bool = False,
    ) -> None:
        """Enforce non-interfering execution: never move OS pointer or hijack foreground tab."""
        if touches_cursor or self.cursor_allowed:
            raise CursorHijackError(f"background worker {self.worker_id} cannot touch foreground cursor ({op})")
        if tab_id and self.foreground_tab_id and tab_id == self.foreground_tab_id:
            raise CursorHijackError(
                f"background worker {self.worker_id} cannot act on active foreground tab {tab_id!r}"
            )
        if self.isolation == "cdp_tab" and tab_id and self.tab_id and tab_id != self.tab_id:
            raise CursorHijackError(
                f"background worker {self.worker_id} locked to tab {self.tab_id!r}, got {tab_id!r}"
            )

    async def consume_step(
        self,
        description: str = "",
        *,
        tab_id: str | None = None,
        touches_cursor: bool = False,
    ) -> int:
        """Cooperatively check cancellation, cursor-hijack guard, and per-task step budget."""
        self.check_cancelled()
        self.assert_no_cursor_hijack(description or "step", tab_id=tab_id, touches_cursor=touches_cursor)
        if self.steps_used >= self.budget.max_steps:
            raise StepBudgetExceeded(self.steps_used, self.budget.max_steps)
        self.steps_used += 1
        if description:
            self.step_log.append(description[:120])
        await asyncio.sleep(0)
        self.check_cancelled()
        return self.steps_used


@dataclass
class WorkerRecord:
    """Observable state of one delegated background worker."""

    worker_id: str
    task_id: int | None
    text: str
    isolation: str
    tab_id: str | None = None
    target_app: str | None = None
    status: str = "running"  # running | done | budget_exceeded | cancelled | timeout | failed
    steps_used: int = 0
    max_steps: int = 20
    summary: str = ""
    error: str = ""
    started_t: float = 0.0
    finished_t: float | None = None

    @property
    def elapsed_ms(self) -> float:
        end = self.finished_t if self.finished_t is not None else time.monotonic()
        return round(max(0.0, (end - self.started_t) * 1000.0), 2)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "worker_id": self.worker_id,
            "task_id": self.task_id,
            "text": self.text,
            "isolation": self.isolation,
            "status": self.status,
            "steps_used": self.steps_used,
            "max_steps": self.max_steps,
            "summary": self.summary,
            "elapsed_ms": self.elapsed_ms,
        }
        if self.tab_id is not None:
            out["tab_id"] = self.tab_id
        if self.target_app is not None:
            out["target_app"] = self.target_app
        if self.error:
            out["error"] = self.error
        return out


def format_completion_notice(rec: WorkerRecord) -> str:
    """Concise single-line HUD/voice completion notification (never leaks secrets)."""
    tag = f"#{rec.task_id}" if rec.task_id is not None else rec.worker_id
    detail = " ".join(redact(rec.summary or rec.error or rec.text).split())[:140]
    if rec.status == "done":
        unit = "step" if rec.steps_used == 1 else "steps"
        return f"Background task {tag} done ({rec.steps_used} {unit}): {detail}"[:220]
    if rec.status == "budget_exceeded":
        return f"Background task {tag} stopped: step budget reached ({rec.steps_used}/{rec.max_steps})"[:220]
    if rec.status == "cancelled":
        return f"Background task {tag} cancelled ({rec.steps_used}/{rec.max_steps} steps)"[:220]
    if rec.status == "timeout":
        return f"Background task {tag} timed out after {rec.steps_used} steps"[:220]
    return f"Background task {tag} failed: {detail}"[:220]


WorkerRunner = Callable[[WorkerContext], Awaitable[str | dict[str, Any] | None]]
TabAllocator = Callable[[str, set[str], str | None], Awaitable[str] | str]
TabReleaser = Callable[[str], Awaitable[None] | None]
CompleteHook = Callable[[WorkerRecord], Awaitable[None] | None]


async def _default_runner(ctx: WorkerContext) -> str:
    await ctx.consume_step(f"background:{ctx.isolation}:{ctx.text[:60]}", tab_id=ctx.tab_id)
    return f"Completed {ctx.text[:80]}"


class BackgroundWorkerPool:
    """Manages isolated concurrent background workers without touching the foreground cursor."""

    def __init__(
        self,
        *,
        max_concurrency: int = 4,
        default_runner: WorkerRunner | None = None,
        tab_allocator: TabAllocator | None = None,
        tab_releaser: TabReleaser | None = None,
        on_complete: CompleteHook | None = None,
        foreground_tab_fn: Callable[[], str | None] | None = None,
    ):
        self.max_concurrency = max(1, int(max_concurrency))
        self.default_runner = default_runner or _default_runner
        self.tab_allocator = tab_allocator
        self.tab_releaser = tab_releaser
        self.on_complete = on_complete
        self.foreground_tab_fn = foreground_tab_fn
        self._sem = asyncio.Semaphore(self.max_concurrency)
        self._seq = 0
        self._records: dict[str, WorkerRecord] = {}
        self._contexts: dict[str, WorkerContext] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._reserved_tabs: set[str] = set()
        self._reserved_apps: set[str] = set()
        self.stats: dict[str, int] = {
            "delegated": 0,
            "completed": 0,
            "cancelled": 0,
            "budget_exceeded": 0,
            "failed": 0,
            "cursor_hijack_blocked": 0,
        }

    def _foreground_tab_id(self) -> str | None:
        if self.foreground_tab_fn is None:
            return None
        try:
            val = self.foreground_tab_fn()
            return str(val) if val else None
        except Exception:
            return None

    async def _allocate_tab(self, worker_id: str, fg_tab: str | None) -> str:
        if self.tab_allocator is not None:
            res = self.tab_allocator(worker_id, set(self._reserved_tabs), fg_tab)
            tab_id = await res if inspect.isawaitable(res) else res
            tab_id = str(tab_id)
        else:
            tab_id = f"bg-tab-{worker_id}"
        if not tab_id or (fg_tab and tab_id == fg_tab) or tab_id in self._reserved_tabs:
            raise CursorHijackError(f"cannot allocate non-isolated or foreground tab {tab_id!r}")
        self._reserved_tabs.add(tab_id)
        return tab_id

    async def _release_isolation(self, rec: WorkerRecord) -> None:
        if rec.tab_id:
            self._reserved_tabs.discard(rec.tab_id)
            if self.tab_releaser is not None:
                try:
                    res = self.tab_releaser(rec.tab_id)
                    if inspect.isawaitable(res):
                        await res
                except Exception:
                    pass
        if rec.target_app:
            self._reserved_apps.discard(rec.target_app)

    async def delegate(
        self,
        text: str,
        *,
        task_id: int | None = None,
        isolation: str = "auto",
        target_app: str | None = None,
        max_steps: int = 20,
        timeout_s: float = 180.0,
        runner: WorkerRunner | None = None,
    ) -> WorkerRecord:
        """Spawn a non-interfering background worker in an isolated CDP tab or Private-mode app."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("delegate requires non-empty text")
        iso = (isolation or "auto").strip().lower()
        if iso not in ISOLATION_MODES:
            raise ValueError(f"unknown isolation mode {isolation!r}")
        budget = WorkerBudget(max_steps=int(max_steps), timeout_s=float(timeout_s))

        self._seq += 1
        worker_id = f"bg-{self._seq}"
        fg_tab = self._foreground_tab_id()

        resolved_iso = "private_app" if (iso == "private_app" or (iso == "auto" and target_app)) else "cdp_tab"
        tab_id: str | None = None
        app_name: str | None = None
        if resolved_iso == "cdp_tab":
            tab_id = await self._allocate_tab(worker_id, fg_tab)
        else:
            app_name = (target_app or "PrivateSession").strip()
            self._reserved_apps.add(app_name)

        ctx = WorkerContext(
            worker_id=worker_id,
            task_id=task_id,
            text=clean_text,
            isolation=resolved_iso,
            tab_id=tab_id,
            target_app=app_name,
            foreground_tab_id=fg_tab,
            budget=budget,
            cursor_allowed=False,
        )
        rec = WorkerRecord(
            worker_id=worker_id,
            task_id=task_id,
            text=clean_text,
            isolation=resolved_iso,
            tab_id=tab_id,
            target_app=app_name,
            status="running",
            steps_used=0,
            max_steps=budget.max_steps,
            started_t=time.monotonic(),
        )
        self._records[worker_id] = rec
        self._contexts[worker_id] = ctx
        self.stats["delegated"] += 1

        use_runner = runner or self.default_runner
        task = asyncio.create_task(self._run_worker(rec, ctx, use_runner), name=f"freefall-worker-{worker_id}")
        self._tasks[worker_id] = task
        return rec

    async def _run_worker(self, rec: WorkerRecord, ctx: WorkerContext, runner: WorkerRunner) -> None:
        try:
            async with self._sem:
                ctx.check_cancelled()
                async with asyncio.timeout(ctx.budget.timeout_s):
                    result = await runner(ctx)
            rec.steps_used = ctx.steps_used
            if isinstance(result, dict):
                rec.summary = str(result.get("summary") or result.get("note") or result.get("result") or "done")[:240]
                if result.get("ok") is False:
                    rec.status = "failed"
                    rec.error = str(result.get("error") or rec.summary)[:240]
                    self.stats["failed"] += 1
                else:
                    rec.status = "done"
                    self.stats["completed"] += 1
            else:
                rec.status = "done"
                rec.summary = str(result or f"Completed {rec.text[:80]}")[:240]
                self.stats["completed"] += 1
        except StepBudgetExceeded as exc:
            rec.steps_used = ctx.steps_used
            rec.status = "budget_exceeded"
            rec.error = str(exc)
            self.stats["budget_exceeded"] += 1
        except CursorHijackError as exc:
            rec.steps_used = ctx.steps_used
            rec.status = "failed"
            rec.error = str(exc)
            self.stats["cursor_hijack_blocked"] += 1
            self.stats["failed"] += 1
        except TimeoutError:
            rec.steps_used = ctx.steps_used
            rec.status = "timeout"
            rec.error = f"exceeded {ctx.budget.timeout_s:.1f}s timeout"
            self.stats["failed"] += 1
        except asyncio.CancelledError:
            rec.steps_used = ctx.steps_used
            rec.status = "cancelled"
            rec.error = "cancelled"
            self.stats["cancelled"] += 1
        except Exception as exc:
            rec.steps_used = ctx.steps_used
            rec.status = "failed"
            rec.error = f"{type(exc).__name__}: {exc}"[:240]
            self.stats["failed"] += 1
        finally:
            rec.finished_t = time.monotonic()
            await self._release_isolation(rec)
            self._contexts.pop(rec.worker_id, None)
            if self.on_complete is not None:
                try:
                    cb = self.on_complete(rec)
                    if inspect.isawaitable(cb):
                        await cb
                except Exception:
                    pass

    def _resolve_id(self, worker_or_task_id: str | int) -> str | None:
        if isinstance(worker_or_task_id, str) and worker_or_task_id in self._records:
            return worker_or_task_id
        for wid, rec in self._records.items():
            if rec.task_id is not None and str(rec.task_id) == str(worker_or_task_id):
                return wid
        return None

    async def cancel(self, worker_or_task_id: str | int) -> bool:
        """Cooperatively cancel one running background worker without affecting others."""
        wid = self._resolve_id(worker_or_task_id)
        if wid is None:
            return False
        ctx = self._contexts.get(wid)
        if ctx is not None:
            ctx.cancelled_event.set()
        task = self._tasks.get(wid)
        if task is None or task.done():
            return False
        task.cancel()
        try:
            async with asyncio.timeout(1.0):
                await asyncio.gather(task, return_exceptions=True)
        except TimeoutError:
            pass
        return True

    async def cancel_all(self) -> int:
        running = [wid for wid, t in list(self._tasks.items()) if not t.done()]
        for wid in running:
            ctx = self._contexts.get(wid)
            if ctx is not None:
                ctx.cancelled_event.set()
            t = self._tasks.get(wid)
            if t is not None and not t.done():
                t.cancel()
        if running:
            tasks = [self._tasks[wid] for wid in running if wid in self._tasks]
            try:
                async with asyncio.timeout(1.5):
                    await asyncio.gather(*tasks, return_exceptions=True)
            except TimeoutError:
                pass
        return len(running)

    def get(self, worker_or_task_id: str | int) -> WorkerRecord | None:
        wid = self._resolve_id(worker_or_task_id)
        return self._records.get(wid) if wid else None

    def active_count(self) -> int:
        return sum(1 for t in self._tasks.values() if not t.done())

    def status(self, worker_or_task_id: str | int | None = None) -> list[dict[str, Any]]:
        if worker_or_task_id is not None:
            rec = self.get(worker_or_task_id)
            return [rec.as_dict()] if rec is not None else []
        return [r.as_dict() for r in self._records.values()]

    async def wait(self, worker_or_task_id: str | int, *, timeout_s: float | None = None) -> WorkerRecord | None:
        wid = self._resolve_id(worker_or_task_id)
        if wid is None:
            return None
        task = self._tasks.get(wid)
        if task is not None and not task.done():
            if timeout_s is not None:
                async with asyncio.timeout(timeout_s):
                    await asyncio.gather(task, return_exceptions=True)
            else:
                await asyncio.gather(task, return_exceptions=True)
        return self._records.get(wid)

    async def wait_all(self, *, timeout_s: float | None = None) -> list[WorkerRecord]:
        pending = [t for t in list(self._tasks.values()) if not t.done()]
        if pending:
            if timeout_s is not None:
                async with asyncio.timeout(timeout_s):
                    await asyncio.gather(*pending, return_exceptions=True)
            else:
                await asyncio.gather(*pending, return_exceptions=True)
        return list(self._records.values())
