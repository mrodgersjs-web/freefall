"""Resolve a spoken target ("the search field", "the second result") to a point.

Order, cheapest first:
1. the accessibility tree from the client (zero model cost, a few ms);
2. a grounding model on the newest frame (configurable: Gemini computer use,
   any vision model through a provider spec, or a local MLX/LM Studio server
   through `openai-compatible:` / `lmstudio:`).

The live model never sends raw coordinates it is unsure of: it names the
target and this module finds it.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from ..capture.ring import FrameRing
from ..commands import POINTER, Command, parse_line
from ..elements import ElementStore, ElementTable
from ..providers.base import Message
from ..types import Frame

TEXT_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "textbox", "searchbox", "spinbutton", "combobox"}
BUTTON_ROLES = {
    "AXButton",
    "AXMenuButton",
    "AXPopUpButton",
    "AXLink",
    "AXCheckBox",
    "AXRadioButton",
    "AXTab",
    "AXMenuItem",
    "button",
    "link",
    "checkbox",
    "radio",
    "switch",
    "tab",
    "menuitem",
    "menuitemradio",
    "option",
}
ROLE_WORDS: dict[str, set[str]] = {
    "field": TEXT_ROLES,
    "box": TEXT_ROLES,
    "input": TEXT_ROLES,
    "textbox": TEXT_ROLES,
    "searchbox": TEXT_ROLES,
    "bar": TEXT_ROLES,
    "button": BUTTON_ROLES,
    "link": {"AXLink", "link"},
    "checkbox": {"AXCheckBox", "checkbox", "switch"},
    "switch": {"AXCheckBox", "checkbox", "switch"},
    "radio": {"AXRadioButton", "radio"},
    "tab": {"AXTab", "AXRadioButton", "tab"},
    "menu": {"AXMenuItem", "AXMenuButton", "AXPopUpButton", "AXMenuBarItem", "menuitem", "menuitemradio", "option"},
    "option": {"AXMenuItem", "option", "menuitem"},
}
ORDINALS = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "last": -1,
}
STOP = {
    "the",
    "a",
    "an",
    "on",
    "in",
    "of",
    "to",
    "at",
    "for",
    "please",
    "that",
    "this",
    "it",
    "one",
    "item",
    "element",
    "named",
    "called",
    "labeled",
    "with",
    "list",
    "page",
    "screen",
    "window",
    "click",
    "open",
    "press",
    "tap",
}
INTERACTIVE = (
    TEXT_ROLES
    | BUTTON_ROLES
    | {"AXCell", "AXRow", "AXMenuBarItem", "AXDisclosureTriangle", "AXImage", "AXStaticText", "gridcell"}
)


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


@dataclass
class Found:
    x: int
    y: int
    label: str
    via: str  # "cdp_dom" | "ax" | "jev+dom" | "ax+choice" | "grounder:<name>"
    ms: float
    score: float = 1.0
    role: str = ""
    dom_node: int | None = None
    handle: Any = None  # normalized NodeHandle when sourced from CDP DOM / browser-harness
    candidate: dict[str, Any] | None = None  # structural candidate metadata (never typed values)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"x": self.x, "y": self.y, "label": self.label, "via": self.via, "ms": round(self.ms, 1)}
        if self.dom_node is not None:
            out["dom_node"] = self.dom_node
        return out


def candidate_text(c: dict) -> str:
    return " ".join(str(c.get(k) or "") for k in ("title", "label", "placeholder", "id", "value"))


def describe(c: dict) -> str:
    name = next((c[k] for k in ("title", "label", "placeholder", "id") if c.get(k)), "")
    return f"{c.get('role', '')} '{name}'".strip()


def score_candidate(target_words: list[str], roles: set[str] | None, c: dict) -> float:
    cw = set(words(candidate_text(c)))
    if not target_words:
        s = 0.6 if roles else 0.0
    else:
        hit = sum(
            1 for w in target_words if w in cw or any(x.startswith(w) or w.startswith(x) for x in cw if len(x) > 2)
        )
        s = hit / len(target_words)
    role = c.get("role", "")
    if roles:
        s = s + 0.3 if role in roles else s * 0.5
    if role == "AXStaticText":
        s *= 0.8
    elif role not in INTERACTIVE:
        s *= 0.6
    if c.get("w", 1) <= 0 or c.get("h", 1) <= 0:
        s = 0.0
    return min(s, 1.0)


def match_ax(target: str, candidates: list[dict], threshold: float = 0.5) -> tuple[dict, float] | None:
    """Best AX candidate for a description, with ordinals ("second result")."""
    toks = words(target)
    ordinal = next((ORDINALS[t] for t in toks if t in ORDINALS), None)
    roles: set[str] | None = None
    for t in toks:
        if t in ROLE_WORDS:
            roles = (roles or set()) | ROLE_WORDS[t]
    content = [t for t in toks if t not in STOP and t not in ORDINALS and t not in ROLE_WORDS]
    scored = [(score_candidate(content, roles, c), c) for c in candidates]
    scored = [(s, c) for s, c in scored if s > 0]
    if not scored:
        return None
    best = max(s for s, _ in scored)
    if best < threshold:
        return None
    if ordinal is None:
        # Equal matches: what sits in an open menu, popover, sheet or dialog
        # wins (it is on top; the one behind may be covered), then the higher.
        s, c = max(scored, key=lambda sc: (sc[0], bool(sc[1].get("layer")), -sc[1].get("y", 0)))
        return c, s
    # Ordinals: among good matches, keep the most common role (rows of
    # results rather than the heading that also says "results"), then count
    # in reading order.
    group = [(s, c) for s, c in scored if s >= best - 0.15]
    counts: dict[str, int] = {}
    for _, c in group:
        counts[c.get("role", "")] = counts.get(c.get("role", ""), 0) + 1
    role = max(counts, key=lambda r: (counts[r], r in INTERACTIVE and r != "AXStaticText"))
    group = sorted(
        (c for _, c in group if c.get("role", "") == role), key=lambda c: (round(c.get("y", 0) / 8), c.get("x", 0))
    )
    if not group:
        return None
    i = len(group) - 1 if ordinal == -1 else ordinal - 1
    if i >= len(group):
        return None
    return group[i], best


class ProviderGrounder:
    """Ask a vision model for one `click X Y` line on the newest frame.

    Works with `gemini-computer-use:<model>` (native computer-use actions on
    a 0-999 grid, mapped back to frame pixels by the adapter), any provider
    that takes images, and local servers (MLX via `mlx_vlm.server` or LM
    Studio) through `openai-compatible:` / `lmstudio:` specs.
    """

    def __init__(self, spec: str, config):
        from ..providers import get_provider

        self.spec = spec
        self.provider = get_provider(spec, config)
        self.name = spec
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        from ..commands import GRID, NORM1000, coordinate_space, grid_to_frame

        grid = coordinate_space(self.provider) == NORM1000  # e.g. Gemini models point on a 0-1000 grid
        units = (
            f"on a 0-{GRID} grid (0 0 top-left, {GRID} {GRID} bottom-right)"
            if grid
            else f"in screenshot pixels (the screenshot is {frame.width}x{frame.height})"
        )
        prompt = (
            f"Click the center of: {target}.\n"
            f'Reply with exactly one line `click X Y` {units}, or `say "not found"` if it is not visible.'
        )
        msgs = [
            Message("system", "You are a GUI grounding model. Output one command line only."),
            Message("user", prompt),
        ]
        text = ""
        self.calls += 1
        async for chunk in self.provider.stream(msgs, images=[frame], max_tokens=200):
            text += chunk
        t = getattr(self.provider, "timing", None)
        self.input_tokens += getattr(t, "input_tokens", 0) or 0
        self.output_tokens += getattr(t, "output_tokens", 0) or 0
        for line in text.splitlines():
            if grid:
                p = parse_line(line, width=GRID + 1, height=GRID + 1)
                p = grid_to_frame(p, frame.width, frame.height) if isinstance(p, Command) else p
            else:
                p = parse_line(line, width=frame.width, height=frame.height)
            if isinstance(p, Command) and p.verb in POINTER and "x" in p.args:
                return int(p.args["x"]), int(p.args["y"])
        return None


AxQuery = Callable[[], Awaitable[list[dict] | None]]
AX_POLL_S = 0.25


class Resolver:
    """6-tier sub-100ms screen & browser resolver:
    0. Parallel CDP DOM (`jev_snapshot.js`) + AX fuzzy match (zero model cost, ~3-10ms);
    1. JEV / Gemini Decision-2 single-pass indexed choice over up to 80 unified DOM + AX items;
    1.5. Local Apple Vision OCR text-box grounding (~6-25ms, zero LLM/network cost, JEV multi-match fusion);
    1.8. Set-of-Mark (SoM) visual tagging hybrid grounder for canvas/WebGL/image/non-DOM targets;
    2. Pixel/ROI vision grounder on the newest frame (Blackwell / rig-vision / Gemini Computer Use)."""

    def __init__(
        self,
        ax_query: AxQuery | None,
        grounder: ProviderGrounder | None,
        frame: Callable[[], Frame | None],
        chooser=None,
        max_choices: int = 80,
        *,
        elements: ElementStore | None = None,
        ring: FrameRing | None = None,
        browser=None,
        selector_memory=None,
        scope_fn: Callable[[], str] | None = None,
        ocr_grounder=None,
        som_grounder=None,
    ):
        self.ax_query = ax_query
        self.elements = elements
        self.ring = ring  # a changed frame wakes a pending AX retry
        self.grounder = grounder
        self.frame = frame
        self.chooser = chooser  # a Decider; None disables the choice tier
        self.max_choices = max_choices
        self.browser = browser  # optional JevBrowserBridge for instant CDP DOM indexing
        self.selector_memory = selector_memory  # optional JevSelectorMemory Tier-0 LRU cache
        self.scope_fn = scope_fn
        self.ocr_grounder = ocr_grounder  # optional Tier 1.5 local Apple Vision OCR grounder
        self.som_grounder = som_grounder  # optional Tier 1.8 Set-of-Mark visual hybrid grounder
        self._last_prewarm_t: float = -1e9
        self._prewarmed_ax: list[dict] | None = None
        self._prewarmed_ax_t: float = -1e9
        self._prewarm_inflight: bool = False
        self.stats = {
            "memory_hit": 0,
            "memory_stale": 0,
            "cdp_fast": 0,
            "ax": 0,
            "jev_dom_choice": 0,
            "ax_choice": 0,
            "ocr": 0,
            "ocr_jev": 0,
            "som": 0,
            "grounder": 0,
            "miss": 0,
            "prewarms": 0,
        }

    def current_scope(self) -> str:
        """Return the current site domain or app name for Tier-0 selector memory."""
        snap = getattr(self.browser, "last_snapshot", None) if self.browser is not None else None
        url = getattr(snap, "url", "") if snap is not None else ""
        if url:
            return str(url)
        if self.scope_fn is not None:
            try:
                return str(self.scope_fn() or "")
            except Exception:
                return ""
        return ""

    def record_verified_anchor(self, target: str, found: Found, *, scope: str | None = None) -> Any:
        """Persist a privacy-safe structural anchor ONLY after a verified click succeeds."""
        if self.selector_memory is None:
            return None
        from .jev_memory import build_anchor_hint

        use_scope = scope if scope is not None else self.current_scope()
        if not use_scope:
            return None
        role, label, hint = build_anchor_hint(found.candidate, handle=found.handle)
        if not role:
            role = found.role
        if not label:
            # Strip leading role prefix from Found.label ("AXButton 'Submit'" -> "Submit")
            raw_lbl = found.label
            if "'" in raw_lbl:
                parts = raw_lbl.split("'")
                if len(parts) >= 2 and parts[1].strip():
                    label = parts[1].strip()
            else:
                label = raw_lbl
        return self.selector_memory.remember(use_scope, target, role=role, label=label, hint=hint)

    async def prewarm(self, *, min_interval_s: float = 0.35) -> bool:
        """Speculatively warm CDP DOM + AX snapshots in parallel while the user is still speaking."""
        if self.browser is None and self.ax_query is None:
            return False
        now = time.monotonic()
        if self._prewarm_inflight or (now - self._last_prewarm_t) < min_interval_s:
            return False
        self._prewarm_inflight = True
        self._last_prewarm_t = now
        try:
            ax_task = self.ax_query() if self.ax_query is not None else None
            dom_task = self.browser.observe() if self.browser is not None else None
            if ax_task is not None and dom_task is not None:
                ax_res, _ = await asyncio.gather(ax_task, dom_task, return_exceptions=True)
                if isinstance(ax_res, list):
                    self._prewarmed_ax = ax_res
                    self._prewarmed_ax_t = time.monotonic()
            elif ax_task is not None:
                try:
                    ax_res = await ax_task
                    if isinstance(ax_res, list):
                        self._prewarmed_ax = ax_res
                        self._prewarmed_ax_t = time.monotonic()
                except Exception:
                    pass
            elif dom_task is not None:
                try:
                    await dom_task
                except Exception:
                    pass
            self.stats["prewarms"] += 1
            return True
        finally:
            self._prewarm_inflight = False

    def _found(
        self,
        c: dict,
        via: str,
        t0: float,
        score: float,
        *,
        override_xy: tuple[int, int] | None = None,
        snap=None,
    ) -> Found:
        x, y = override_xy if override_xy is not None else (int(c["x"] + c["w"] / 2), int(c["y"] + c["h"] / 2))
        dom_node = c.get("dom_node")
        handle = None
        if isinstance(dom_node, int) and c.get("source") in ("cdp_dom", "browser_harness"):
            from .jev_browser import normalize_node_handle

            guard = c.get("guard")
            if guard is None and snap is not None and isinstance(getattr(snap, "guards", None), dict):
                guard = snap.guards.get(str(dom_node), snap.guards.get(dom_node))
            transport = getattr(self.browser, "transport", None) or getattr(snap, "transport", None) or "cdp_ws"
            cand = dict(c)
            if override_xy is not None:
                cand["cx"], cand["cy"] = x, y
            handle = normalize_node_handle(cand, guard=guard, transport=transport)
        return Found(
            x,
            y,
            describe(c),
            via,
            (time.perf_counter() - t0) * 1000,
            score,
            c.get("role", ""),
            dom_node=dom_node if isinstance(dom_node, int) else None,
            handle=handle,
            candidate={k: c[k] for k in ("role", "title", "label", "placeholder", "id", "source") if k in c},
        )

    async def _verified_xy(self, c: dict, snap) -> tuple[int, int] | None:
        """If candidate comes from CDP DOM, hit-test & refresh coordinates before clicking."""
        if self.browser is None or c.get("source") not in ("cdp_dom", "browser_harness"):
            return None
        dom_node = c.get("dom_node")
        if not isinstance(dom_node, int):
            return None
        expected_guard = snap.guards.get(str(dom_node)) if snap and isinstance(snap.guards, dict) else None
        try:
            return await self.browser.verify_and_hit_test(dom_node, expected_guard)
        except Exception:
            return None

    async def _choose(self, target: str, cands: list[dict], snap=None) -> dict | None:
        from ..decide.base import Question
        from .jev_browser import format_jev_option

        usable = [c for c in cands if c.get("w", 0) > 0 and c.get("h", 0) > 0][: self.max_choices]
        if not usable:
            return None
        # Reading order, numbered, so "second" and "below X" are answerable.
        usable.sort(key=lambda c: (round(c.get("y", 0) / 8), c.get("x", 0)))
        has_dom = any(c.get("source") == "cdp_dom" for c in usable)
        if has_dom:
            options = [format_jev_option(i + 1, c) for i, c in enumerate(usable)]
        else:
            options = [
                f"{i + 1}. {describe(c)}" + (f" = {c['value'][:40]!r}" if c.get("value") else "")
                for i, c in enumerate(usable)
            ]
        options.append("none of these")
        q = Question(
            name="target",
            kind="choice",
            instructions=(
                "Interactive elements on screen in reading order (top to bottom). "
                "Use label, role, current value, and checked/selected/expanded state. "
                f"Which single element does the user mean by: {target!r}?"
            ),
            options=options,
        )
        state: dict[str, Any] = {"indexed_action_space": True, "candidate_count": len(usable)}
        if snap is not None:
            state["page"] = {"url": snap.url, "title": snap.title, "text": snap.text[:1500]}
        try:
            async with asyncio.timeout(6):
                if has_dom:
                    answers = await self.chooser.decide([q], state=state)
                else:
                    answers = await self.chooser.decide([q])
        except Exception:
            return None
        a = answers[0] if answers else None
        if a is None or not a.choice or a.choice == "none of these":
            return None
        p = (a.probabilities or {}).get(a.choice, a.confidence if a.confidence is not None else 1.0)
        if p is not None and p < 0.4:
            return None
        return usable[options.index(a.choice)] if a.choice in options else None

    async def _matching_table(self, target: str, previous: ElementTable | None) -> None:
        while True:
            previous = await self.elements.next_table(previous)
            if match_ax(target, list(previous.elements.values())):
                return

    async def _wait_for_retry(self, target: str, previous: ElementTable | None, delay: float, seq: int) -> None:
        """Wait up to `delay` for a reason to query AX again: a pushed table
        that matches (never act on its coordinates) or a changed screen frame
        after `seq` (public #71: the control usually appears with the frame,
        so the retry runs then instead of at the end of a fixed delay)."""
        waits = []
        if self.elements is not None:
            waits.append(self._matching_table(target, previous))
        if self.ring is not None:
            waits.append(self.ring.wait_for(lambda f: f.seq > seq and f.changed, timeout=delay))
        if not waits:
            await asyncio.sleep(delay)
            return
        tasks = [asyncio.ensure_future(w) for w in waits]
        try:
            # The table can be truncated or the client may not push one: the delay still bounds the wait.
            await asyncio.wait(tasks, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def find(self, target: str, *, wait_s: float = 1.5) -> Found | None:
        """Tier-0 selector memory -> parallel CDP DOM + AX fast match -> JEV / Gemini Decision-2 -> grounder."""
        from .jev_browser import merge_dom_and_ax

        t0 = time.perf_counter()
        deadline = t0 + wait_s
        cands: list[dict] | None = None
        snap = None

        # Tier 0a: Consult per-site / per-app JEV selector memory BEFORE full CDP/AX lookup (<5ms).
        if self.selector_memory is not None:
            scope = self.current_scope()
            anchor = self.selector_memory.lookup(scope, target) if scope else None
            if anchor is not None:
                warm_snap = getattr(self.browser, "last_snapshot", None) if self.browser is not None else None
                warm_dom = list(warm_snap.elements) if warm_snap is not None and getattr(warm_snap, "elements", None) else []
                warm_ax: list[dict] = []
                if self._prewarmed_ax is not None and (time.monotonic() - self._prewarmed_ax_t) <= 0.45:
                    warm_ax = list(self._prewarmed_ax)
                elif self.elements is not None and self.elements.latest is not None:
                    warm_ax = list(self.elements.latest.elements.values())
                fast_cands = merge_dom_and_ax(warm_dom, warm_ax) if warm_dom else warm_ax
                if fast_cands:
                    matched = self.selector_memory.match_candidates(anchor, fast_cands)
                    if matched is not None:
                        if matched.get("source") in ("cdp_dom", "browser_harness"):
                            xy = await self._verified_xy(matched, warm_snap)
                            if xy is not None:
                                self.stats["memory_hit"] += 1
                                return self._found(matched, "jev_memory", t0, 0.99, override_xy=xy, snap=warm_snap)
                            # Cached DOM node went stale: evict and fall through to fresh CDP/AX lookup.
                            self.stats["memory_stale"] += 1
                            self.selector_memory.invalidate(scope, target)
                        else:
                            self.stats["memory_hit"] += 1
                            return self._found(matched, "jev_memory", t0, 0.99)
                    else:
                        self.stats["memory_stale"] += 1
                        self.selector_memory.invalidate(scope, target)

        # Tier 0b: Fast CDP DOM snapshot + AX query in parallel
        while self.ax_query is not None or self.browser is not None:
            previous = self.elements.latest if self.elements is not None else None
            seq = self.ring.seq if self.ring is not None else 0
            hot_ax: list[dict] | None = None
            if self._prewarmed_ax is not None and (time.monotonic() - self._prewarmed_ax_t) <= 0.45:
                hot_ax = self._prewarmed_ax
                self._prewarmed_ax = None
            ax_task = None if hot_ax is not None else (self.ax_query() if self.ax_query is not None else None)
            dom_task = self.browser.observe() if self.browser is not None else None

            ax_cands: list[dict] | None = hot_ax
            if ax_task is not None and dom_task is not None:
                ax_cands, snap = await asyncio.gather(ax_task, dom_task)
            elif ax_task is not None:
                ax_cands = await ax_task
            elif dom_task is not None:
                snap = await dom_task

            dom_cands = snap.elements if snap is not None else None
            if ax_cands is None and not dom_cands:
                break
            cands = merge_dom_and_ax(dom_cands, ax_cands) if dom_cands else ax_cands

            if cands:
                m = match_ax(target, cands)
                if m:
                    c, s = m
                    if c.get("source") in ("cdp_dom", "browser_harness"):
                        xy = await self._verified_xy(c, snap)
                        self.stats["cdp_fast"] += 1
                        return self._found(c, "cdp_dom", t0, s, override_xy=xy, snap=snap)
                    self.stats["ax"] += 1
                    return self._found(c, "ax", t0, s)

            # If we already have rich CDP DOM candidates and a JEV/Decision chooser, skip slow AX polling
            # and jump straight to single-pass JEV indexed choice (~35ms) instead of sleeping 1.5s!
            if dom_cands and self.chooser is not None:
                break
            if self.ax_query is None:
                break
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            await self._wait_for_retry(target, previous, min(AX_POLL_S, remaining), seq)

        # Tier 1: JEV / Gemini Decision-2 indexed choice over unified DOM + AX table
        if cands and self.chooser is not None:
            c = await self._choose(target, cands, snap=snap)
            if c is not None:
                if c.get("source") in ("cdp_dom", "browser_harness"):
                    xy = await self._verified_xy(c, snap)
                    self.stats["jev_dom_choice"] += 1
                    return self._found(c, "jev+dom", t0, 0.85, override_xy=xy, snap=snap)
                self.stats["ax_choice"] += 1
                return self._found(c, "ax+choice", t0, 0.8)

        # Tier 1.5: Local Apple Vision OCR text-box grounding (~6-25ms, zero LLM/network cost)
        frame = self.frame()
        if self.ocr_grounder is not None and frame is not None:
            try:
                async with asyncio.timeout(2.5):
                    ocr = await self.ocr_grounder.locate(target, frame, chooser=self.chooser)
            except Exception:
                ocr = None
            if ocr is not None:
                if ocr.via == "ocr+jev":
                    self.stats["ocr_jev"] += 1
                else:
                    self.stats["ocr"] += 1
                return Found(
                    ocr.x,
                    ocr.y,
                    ocr.box.text,
                    ocr.via,
                    (time.perf_counter() - t0) * 1000,
                    ocr.score,
                    "ocr_text",
                    candidate=ocr.box.as_candidate(),
                )

        # Tier 1.8: Set-of-Mark visual tagging hybrid grounder (canvas/WebGL/image/non-DOM UI)
        if self.som_grounder is not None and frame is not None:
            try:
                async with asyncio.timeout(8):
                    som = await self.som_grounder.locate(target, frame, ax_elements=cands)
            except Exception:
                som = None
            if som is not None:
                self.stats["som"] += 1
                return Found(
                    som.x,
                    som.y,
                    som.box.label or target,
                    f"som:{som.picker}",
                    (time.perf_counter() - t0) * 1000,
                    som.confidence,
                    som.box.role,
                    candidate={
                        "role": som.box.role,
                        "label": som.box.label or target,
                        "source": f"som:{som.box.source}",
                    },
                )

        # Tier 2: Pixel/ROI vision grounder on newest frame
        if self.grounder is not None and frame is not None:
            try:
                async with asyncio.timeout(15):
                    pt = await self.grounder.locate(target, frame)
            except Exception:
                pt = None
            if pt:
                self.stats["grounder"] += 1
                return Found(
                    pt[0], pt[1], target, f"grounder:{self.grounder.name}", (time.perf_counter() - t0) * 1000, 0.7
                )
        self.stats["miss"] += 1
        return None
