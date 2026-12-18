"""Idempotent CDP WebSocket reconnect and tab re-attachment on navigation or renderer crash.

Features:
- Coalesces concurrent reconnect calls under one async lock (zero duplicate sockets).
- Detects navigation/frame-detach/renderer-crash/WebSocket-close errors.
- Re-attaches to the exact `target_id` when present, else falls back to URL/title match
  across Chrome, Brave, Arc, and Aside loopback tabs.
- Enforces bounded exponential backoff with deterministic/seeded jitter and zero leaked
  sockets or background tasks.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from .jev_browser import BrowserTab, JevBrowserBridge

T = TypeVar("T")

_CRASH_MARKERS = (
    "inspector.targetcrashed",
    "target crashed",
    "target.targetdestroyed",
    "target closed",
    "session closed",
    "execution context was destroyed",
    "cannot find context",
    "frame was detached",
    "navigated",
    "connectionclosed",
    "no loopback cdp",
    "broken pipe",
    "connection reset",
)


def classify_cdp_disconnect(exc_or_msg: BaseException | str) -> str:
    """Classify a CDP disconnect cause (`crash` | `navigation` | `timeout` | `socket_closed`)."""
    if isinstance(exc_or_msg, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    msg = f"{type(exc_or_msg).__name__}: {exc_or_msg}".lower() if isinstance(exc_or_msg, BaseException) else str(exc_or_msg).lower()
    if "crashed" in msg or "targetdestroyed" in msg or "target closed" in msg:
        return "crash"
    if "context was destroyed" in msg or "navigat" in msg or "frame was detached" in msg:
        return "navigation"
    if "timeout" in msg:
        return "timeout"
    return "socket_closed"


def is_recoverable_cdp_error(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, OSError, TimeoutError, asyncio.TimeoutError)):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in msg for marker in _CRASH_MARKERS)


@dataclass(frozen=True, slots=True)
class ReconnectPolicy:
    base_delay_s: float = 0.05
    max_delay_s: float = 2.0
    max_retries: int = 5
    jitter_ratio: float = 0.2

    def delay_s(self, attempt: int, *, rng: random.Random | None = None) -> float:
        """Bounded exponential backoff delay with symmetric jitter for 1-based `attempt`."""
        exp = self.base_delay_s * (2 ** max(0, int(attempt) - 1))
        capped = min(self.max_delay_s, exp)
        if self.jitter_ratio <= 0:
            return round(capped, 4)
        gen = rng if rng is not None else random
        jitter = (gen.random() * 2.0 - 1.0) * self.jitter_ratio * capped
        return round(min(self.max_delay_s, max(0.0, capped + jitter)), 4)


class CdpReconnectController:
    """Idempotent reconnect + tab re-attachment coordinator for `JevBrowserBridge`."""

    def __init__(
        self,
        bridge: JevBrowserBridge,
        *,
        policy: ReconnectPolicy | None = None,
        rng: random.Random | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.bridge = bridge
        self.policy = policy or ReconnectPolicy()
        self._rng = rng
        self._sleep = sleep_fn
        self._lock = asyncio.Lock()
        self._generation: int = 0
        self.last_target_id: str | None = None
        self.last_url: str = ""
        self.last_title: str = ""
        self.last_browser: str | None = None
        self.last_disconnect_reason: str = ""
        self.stats: dict[str, int] = {
            "reconnect_calls": 0,
            "coalesced_calls": 0,
            "reconnect_attempts": 0,
            "reconnect_successes": 0,
            "reconnect_failures": 0,
            "target_reattached_exact": 0,
            "target_reattached_fallback": 0,
        }

    def remember_tab(self, tab: BrowserTab | None) -> None:
        if tab is None:
            return
        self.last_target_id = tab.target_id
        self.last_url = tab.url
        self.last_title = tab.title
        self.last_browser = tab.browser

    @property
    def open_socket_count(self) -> int:
        return 1 if self.bridge.is_connected else 0

    async def _pick_reattach_target(self) -> tuple[BrowserTab | None, str]:
        tabs = await self.bridge.list_tabs(browser=self.last_browser, include_internal=False)
        if not tabs and self.last_browser is not None:
            tabs = await self.bridge.list_tabs(include_internal=False)
        if not tabs:
            return None, "none"
        if self.last_target_id:
            for t in tabs:
                if t.target_id == self.last_target_id:
                    return t, "exact"
        if self.last_url:
            found = await self.bridge.find_tab(self.last_url, browser=self.last_browser, min_score=0.4)
            if found is not None:
                return found, "fallback"
        if self.last_title:
            found = await self.bridge.find_tab(self.last_title, browser=self.last_browser, min_score=0.4)
            if found is not None:
                return found, "fallback"
        return tabs[0], "fallback"

    async def reconnect(self, *, reason: str = "socket_closed", force: bool = False) -> BrowserTab | None:
        """Idempotently close any broken CDP socket and re-attach to the target tab with bounded backoff."""
        self.stats["reconnect_calls"] += 1
        start_gen = self._generation
        async with self._lock:
            # Idempotent coalescing: if already connected (or another coroutine just reconnected), reuse it.
            if not force and self.bridge.is_connected and (self._generation > start_gen or self.bridge.active_tab is not None):
                self.stats["coalesced_calls"] += 1
                return self.bridge.active_tab

            self.last_disconnect_reason = reason
            if self.bridge.active_tab is not None:
                self.remember_tab(self.bridge.active_tab)

            for attempt in range(1, self.policy.max_retries + 1):
                self.stats["reconnect_attempts"] += 1
                # Always close prior socket cleanly before opening a new one (zero socket leak).
                await self.bridge.close()
                try:
                    async with asyncio.timeout(max(0.5, self.bridge.timeout_s * 3.0)):
                        tab, match_kind = await self._pick_reattach_target()
                        if tab is not None:
                            attached = await self.bridge.activate_tab(tab.target_id, activate_in_browser=False)
                            if attached is not None:
                                self.remember_tab(attached)
                                self._generation += 1
                                self.stats["reconnect_successes"] += 1
                                if match_kind == "exact":
                                    self.stats["target_reattached_exact"] += 1
                                else:
                                    self.stats["target_reattached_fallback"] += 1
                                return attached
                except Exception:
                    await self.bridge.close()

                if attempt < self.policy.max_retries:
                    delay = self.policy.delay_s(attempt, rng=self._rng)
                    if delay > 0:
                        await self._sleep(delay)

            self.stats["reconnect_failures"] += 1
            return None

    async def call_with_reconnect(self, op: Callable[[], Awaitable[T]]) -> T:
        """Execute a CDP operation and self-heal once on navigation, crash, or socket drop."""
        try:
            res = await op()
            if self.bridge.active_tab is not None:
                self.remember_tab(self.bridge.active_tab)
            return res
        except Exception as exc:
            if not is_recoverable_cdp_error(exc):
                raise
            reason = classify_cdp_disconnect(exc)
            attached = await self.reconnect(reason=reason, force=True)
            if attached is None:
                raise
            return await op()

    async def close(self) -> None:
        async with self._lock:
            await self.bridge.close()

    def status(self) -> dict[str, Any]:
        return {
            "connected": self.bridge.is_connected,
            "open_sockets": self.open_socket_count,
            "generation": self._generation,
            "last_target_id": self.last_target_id,
            "last_url": self.last_url,
            "last_browser": self.last_browser,
            "last_disconnect_reason": self.last_disconnect_reason,
            **self.stats,
        }
