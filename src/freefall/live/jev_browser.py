"""JEV-Ultrafast Browser CDP Bridge for Freefall.

Connects over loopback-only Chrome DevTools Protocol (Aside / Chrome / Brave / Arc / Edge)
to index up to 250 live interactive DOM elements in a single ~5 ms pass (`jev_snapshot.js`),
maps viewport bounding rects into screen pixel coordinates, merges DOM + macOS AX candidates
into one unified indexed action space for single-pass JEV / Gemini Decision-2 selection, and
provides `cache.guard` + `elementFromPoint` hit-test freshness verification before click.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from websockets.asyncio.client import connect

from ..config import _is_loopback

SNAPSHOT_JS = Path(__file__).with_name("jev_snapshot.js").read_text(encoding="utf-8")
INTERNAL_SCHEMES = ("chrome://", "chrome-untrusted://", "devtools://", "chrome-extension://", "about:")


@dataclass
class BrowserSnapshot:
    url: str
    title: str
    text: str
    viewport: dict[str, Any]
    elements: list[dict[str, Any]]
    guards: dict[str, Any] = field(default_factory=dict)
    page_key: Any = None
    captured_at: float = 0.0
    ms: float = 0.0


def validate_cdp_url(url: str) -> str:
    """Enforce loopback-only CDP URLs (zero SSRF / network exfiltration)."""
    raw = (url or "").strip().rstrip("/")
    if not raw:
        raise ValueError("empty browser_cdp_url")
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "ws"):
        raise ValueError(f"browser_cdp_url must use http:// or ws:// on loopback, got {parsed.scheme!r}")
    if not _is_loopback(parsed.hostname):
        raise ValueError(f"browser_cdp_url must target loopback only, refused host {parsed.hostname!r}")
    return raw


def viewport_rect_to_screen(
    rect: dict[str, Any],
    viewport: dict[str, Any],
    *,
    frame_width: int = 0,
    frame_height: int = 0,
    scale_dpr: bool = False,
) -> tuple[int, int, int, int]:
    """Convert CSS viewport rect {x, y, w, h} to macOS screen logical (or frame) coordinates."""
    screen_x = float(viewport.get("screenX") or 0.0)
    screen_y = float(viewport.get("screenY") or 0.0)
    chrome_left = float(viewport.get("chromeLeft") or 0.0)
    chrome_top = float(viewport.get("chromeTop") or 0.0)
    dpr = float(viewport.get("dpr") or 1.0) if scale_dpr else 1.0

    x = (screen_x + chrome_left + float(rect.get("x") or 0.0)) * dpr
    y = (screen_y + chrome_top + float(rect.get("y") or 0.0)) * dpr
    w = max(1.0, float(rect.get("w") or 0.0) * dpr)
    h = max(1.0, float(rect.get("h") or 0.0) * dpr)

    if frame_width > 0:
        x = max(0.0, min(x, float(frame_width - 1)))
    if frame_height > 0:
        y = max(0.0, min(y, float(frame_height - 1)))
    return int(round(x)), int(round(y)), int(round(w)), int(round(h))


def snapshot_to_candidates(raw: dict[str, Any], *, scale_dpr: bool = False) -> BrowserSnapshot:
    """Normalize raw `jev_snapshot.js` payload into Freefall candidate dicts."""
    viewport = raw.get("viewport") or {}
    elements: list[dict[str, Any]] = []
    for idx, act in enumerate(raw.get("actions") or [], start=1):
        if not isinstance(act, dict):
            continue
        rect = act.get("rect")
        if not isinstance(rect, dict):
            continue
        x, y, w, h = viewport_rect_to_screen(rect, viewport, scale_dpr=scale_dpr)
        if w <= 0 or h <= 0:
            continue
        cand: dict[str, Any] = {
            "id": f"dom:{act.get('node', idx)}",
            "dom_node": act.get("node"),
            "role": str(act.get("role") or ""),
            "title": str(act.get("label") or ""),
            "label": str(act.get("label") or ""),
            "value": str(act.get("value") or ""),
            "kind": str(act.get("kind") or "click"),
            "editable": bool(act.get("editable")),
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "layer": 1,  # DOM elements sit inside the active page surface
            "source": "cdp_dom",
        }
        for state_key in ("checked", "selected", "expanded"):
            if state_key in act:
                cand[state_key] = act[state_key]
        elements.append(cand)
    return BrowserSnapshot(
        url=str(raw.get("url") or ""),
        title=str(raw.get("title") or ""),
        text=str(raw.get("text") or ""),
        viewport=viewport,
        elements=elements,
        guards=raw.get("guards") if isinstance(raw.get("guards"), dict) else {},
        page_key=raw.get("page_key"),
        captured_at=time.monotonic(),
    )


def merge_dom_and_ax(
    dom_elements: list[dict[str, Any]] | None,
    ax_elements: list[dict[str, Any]] | None,
    *,
    dedup_px: float = 12.0,
) -> list[dict[str, Any]]:
    """Fuse CDP DOM elements and macOS AX elements into one deduplicated candidate list.

    DOM elements come first (richer ARIA/value/checked/dom_node metadata); AX elements whose
    center is within `dedup_px` of an already included DOM element with overlapping label/role
    are dropped so the JEV/Gemini choice table stays dense and duplicate-free.
    """
    merged: list[dict[str, Any]] = []
    dom_centers: list[tuple[float, float]] = []
    for c in dom_elements or ():
        if c.get("w", 0) <= 0 or c.get("h", 0) <= 0:
            continue
        item = dict(c)
        item.setdefault("source", "cdp_dom")
        merged.append(item)
        dom_centers.append((item["x"] + item["w"] / 2.0, item["y"] + item["h"] / 2.0))

    for c in ax_elements or ():
        if c.get("w", 0) <= 0 or c.get("h", 0) <= 0:
            continue
        cx = c["x"] + c["w"] / 2.0
        cy = c["y"] + c["h"] / 2.0
        duplicate = False
        for dx, dy in dom_centers:
            if math.hypot(cx - dx, cy - dy) <= dedup_px:
                duplicate = True
                break
        if duplicate:
            continue
        item = dict(c)
        item.setdefault("source", "ax")
        merged.append(item)
    return merged


def format_jev_option(index: int, c: dict[str, Any]) -> str:
    """Compact `jev-ultrafast`-style option line preserving role, label, value, and ARIA states."""
    name = next((str(c[k]).strip() for k in ("title", "label", "placeholder", "id") if c.get(k)), "")
    role = str(c.get("role") or "").strip()
    head = f"[{index}] {role} '{name}'".strip()
    extras: list[str] = []
    if c.get("value"):
        extras.append(f"val={str(c['value'])[:40]!r}")
    for flag in ("checked", "selected", "expanded"):
        if c.get(flag) is not None:
            extras.append(f"{flag}={c[flag]}")
    if c.get("source") == "cdp_dom":
        extras.append("web")
    return head + (" (" + ", ".join(extras) + ")" if extras else "")


class JevBrowserBridge:
    """Persistent async loopback-only CDP client running `jev_snapshot.js` in ~5 ms."""

    def __init__(
        self,
        cdp_url: str = "http://127.0.0.1:9222",
        *,
        cache_ttl_s: float = 0.15,
        backoff_s: float = 3.0,
        timeout_s: float = 0.45,
        scale_dpr: bool = False,
    ):
        self.cdp_url = validate_cdp_url(cdp_url)
        self.cache_ttl_s = float(cache_ttl_s)
        self.backoff_s = float(backoff_s)
        self.timeout_s = float(timeout_s)
        self.scale_dpr = bool(scale_dpr)
        self._ws: Any = None
        self._ws_url: str = ""
        self._req_id: int = 0
        self._last_snapshot: BrowserSnapshot | None = None
        self._down_until: float = 0.0
        self._lock = asyncio.Lock()
        self.stats: dict[str, int] = {"snapshots": 0, "cache_hits": 0, "errors": 0, "hit_tests": 0}

    def invalidate(self) -> None:
        self._last_snapshot = None

    async def _discover_ws_url(self) -> str | None:
        if self.cdp_url.startswith("ws://"):
            return self.cdp_url
        async with httpx.AsyncClient(timeout=self.timeout_s, trust_env=False) as http:
            resp = await http.get(f"{self.cdp_url}/json/list")
            if resp.status_code >= 400:
                return None
            targets = resp.json()
        if not isinstance(targets, list):
            return None
        # Prefer the first active non-internal page target
        fallback = None
        for t in targets:
            if not isinstance(t, dict) or t.get("type") != "page":
                continue
            ws = t.get("webSocketDebuggerUrl")
            if not isinstance(ws, str) or not ws.startswith("ws://"):
                continue
            if not _is_loopback(urlsplit(ws).hostname):
                continue
            url = str(t.get("url") or "")
            if not url.startswith(INTERNAL_SCHEMES):
                return ws
            fallback = fallback or ws
        return fallback

    async def _ensure_ws(self) -> Any | None:
        if self._ws is not None and getattr(self._ws, "state", None) is not None:
            # websockets 15 State.OPEN == 1
            if str(getattr(self._ws, "state", "")).endswith("OPEN") or getattr(self._ws, "state", 0) == 1:
                return self._ws
        await self.close()
        ws_url = await self._discover_ws_url()
        if not ws_url:
            return None
        self._ws_url = ws_url
        self._ws = await connect(ws_url, open_timeout=self.timeout_s, proxy=None, max_size=8 * 1024 * 1024)
        return self._ws

    async def _cdp(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        ws = await self._ensure_ws()
        if ws is None:
            raise RuntimeError("no loopback CDP page target available")
        self._req_id += 1
        rid = self._req_id
        await ws.send(json.dumps({"id": rid, "method": method, "params": params or {}}))
        deadline = time.monotonic() + self.timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"CDP {method} timed out")
            raw = await asyncio.wait_for(ws.recv(), timeout=rem)
            msg = json.loads(raw)
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(str(msg["error"]))
                return msg.get("result") or {}

    async def observe(self, *, force: bool = False) -> BrowserSnapshot | None:
        now = time.monotonic()
        if not force and self._last_snapshot is not None and (now - self._last_snapshot.captured_at) <= self.cache_ttl_s:
            self.stats["cache_hits"] += 1
            return self._last_snapshot
        if now < self._down_until:
            return None
        async with self._lock:
            now = time.monotonic()
            if not force and self._last_snapshot is not None and (now - self._last_snapshot.captured_at) <= self.cache_ttl_s:
                self.stats["cache_hits"] += 1
                return self._last_snapshot
            if now < self._down_until:
                return None
            t0 = time.perf_counter()
            try:
                res = await self._cdp("Runtime.evaluate", {"expression": SNAPSHOT_JS, "returnByValue": True})
                if res.get("exceptionDetails"):
                    return None
                val = (res.get("result") or {}).get("value")
                if not isinstance(val, dict):
                    return None
                snap = snapshot_to_candidates(val, scale_dpr=self.scale_dpr)
                snap.ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._last_snapshot = snap
                self.stats["snapshots"] += 1
                return snap
            except Exception:
                self.stats["errors"] += 1
                self._down_until = time.monotonic() + self.backoff_s
                await self.close()
                return None

    async def verify_and_hit_test(self, dom_node: int, expected_guard: Any = None) -> tuple[int, int] | None:
        """Verify element freshness (`cache.guard`) and topmost visibility (`elementFromPoint`)."""
        hit = await self._hit_test_raw(dom_node, expected_guard)
        if hit is None:
            return None
        snap = self._last_snapshot
        viewport = snap.viewport if snap else {}
        x, y, w, h = viewport_rect_to_screen(hit["rect"], viewport, scale_dpr=self.scale_dpr)
        return int(x + w / 2), int(y + h / 2)

    async def _hit_test_raw(self, dom_node: int, expected_guard: Any = None) -> dict[str, Any] | None:
        if type(dom_node) is not int or dom_node <= 0:
            return None
        async with self._lock:
            try:
                res = await self._cdp(
                    "Runtime.evaluate",
                    {
                        "expression": f"window.__jevFast ? window.__jevFast.hitTest({dom_node}) : null",
                        "returnByValue": True,
                    },
                )
                val = (res.get("result") or {}).get("value")
                if not isinstance(val, dict):
                    return None
                if expected_guard is not None and val.get("guard") != expected_guard:
                    return None
                self.stats["hit_tests"] += 1
                return val
            except Exception:
                return None

    async def click_node(self, dom_node: int, expected_guard: Any = None) -> dict[str, Any] | None:
        """Hit-test guarded direct CDP click without moving the system mouse cursor.

        Caller MUST run Freefall's safety gate before invoking this method.
        Returns `{"x": vx, "y": vy, "dom_node": dom_node}` on success, or None if stale/covered.
        """
        hit = await self._hit_test_raw(dom_node, expected_guard)
        if hit is None:
            return None
        vx, vy = float(hit["x"]), float(hit["y"])
        async with self._lock:
            for ev_type in ("mousePressed", "mouseReleased"):
                await self._cdp(
                    "Input.dispatchMouseEvent",
                    {"type": ev_type, "x": vx, "y": vy, "button": "left", "clickCount": 1},
                )
        self.invalidate()
        return {"x": vx, "y": vy, "dom_node": dom_node}

    async def fill_node(
        self, dom_node: int, text: str, expected_guard: Any = None, *, is_darwin: bool = True
    ) -> dict[str, Any] | None:
        """Hit-test guarded direct CDP click + select-all + Input.insertText."""
        hit = await self._hit_test_raw(dom_node, expected_guard)
        if hit is None:
            return None
        vx, vy = float(hit["x"]), float(hit["y"])
        mod = 4 if is_darwin else 2
        async with self._lock:
            for ev_type in ("mousePressed", "mouseReleased"):
                await self._cdp(
                    "Input.dispatchMouseEvent",
                    {"type": ev_type, "x": vx, "y": vy, "button": "left", "clickCount": 1},
                )
            await self._cdp(
                "Input.dispatchKeyEvent",
                {"type": "keyDown", "key": "a", "code": "KeyA", "modifiers": mod, "commands": ["selectAll"]},
            )
            await self._cdp(
                "Input.dispatchKeyEvent",
                {"type": "keyUp", "key": "a", "code": "KeyA", "modifiers": mod},
            )
            await self._cdp("Input.insertText", {"text": text})
        self.invalidate()
        return {"x": vx, "y": vy, "dom_node": dom_node, "chars": len(text)}

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
