"""JEV-Ultrafast Browser CDP Bridge for Freefall.

Connects over loopback-only Chrome DevTools Protocol (Aside / Chrome / Brave / Arc / Edge)
with automatic port discovery across ``9222``, ``9223``, and ``9333`` plus optional
``~/Developer/browser-harness`` Unix socket fallback.

Indexes up to 250 live interactive DOM elements in a single ~5 ms pass (`jev_snapshot.js`),
normalizes every node handle into one typed action contract (`NodeHandle` / `JevActionResult`),
executes cursor-free direct actions (`click_node`, `fill_node`, `select_node`, `scroll_page`)
strictly after Freefall's safety gate approves, verifies registration in <30 ms via `page_key`
DOM mutation or AX focus delta with at most 1 instant retry, and signals clean Quartz/AX
fallback whenever a node is stale, covered, or missing.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import re
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote as urlquote, urlsplit

import httpx
from websockets.asyncio.client import connect

from ..config import _is_loopback

SNAPSHOT_JS = Path(__file__).with_name("jev_snapshot.js").read_text(encoding="utf-8")
INTERNAL_SCHEMES = ("chrome://", "chrome-untrusted://", "devtools://", "chrome-extension://", "about:")
DEFAULT_CDP_PORTS: tuple[int, ...] = (9222, 9223, 9333)
DEFAULT_HARNESS_DIR = Path.home() / "Developer" / "browser-harness"


@dataclass(frozen=True)
class NodeHandle:
    """Normalized typed browser node handle shared across CDP WS and browser-harness IPC."""

    dom_node: int
    role: str = ""
    label: str = ""
    kind: str = "click"  # "click" | "fill" | "select" | "scroll"
    x: int = 0  # screen center x
    y: int = 0  # screen center y
    w: int = 0
    h: int = 0
    editable: bool = False
    value: str = ""
    guard: Any = None
    source: str = "cdp_dom"
    transport: str = "cdp_ws"  # "cdp_ws" | "unix_socket"

    def as_candidate(self) -> dict[str, Any]:
        """Convert to a Freefall candidate/element dict for SafetyGate and Resolver."""
        left = int(round(self.x - self.w / 2.0)) if self.w > 0 else self.x
        top = int(round(self.y - self.h / 2.0)) if self.h > 0 else self.y
        return {
            "id": f"dom:{self.dom_node}",
            "dom_node": self.dom_node,
            "role": self.role,
            "title": self.label,
            "label": self.label,
            "value": self.value,
            "kind": self.kind,
            "editable": self.editable,
            "x": left,
            "y": top,
            "w": max(1, self.w),
            "h": max(1, self.h),
            "layer": 1,
            "source": self.source,
            "transport": self.transport,
            "guard": self.guard,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "dom_node": self.dom_node,
            "role": self.role,
            "label": self.label,
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "editable": self.editable,
            "value": self.value,
            "source": self.source,
            "transport": self.transport,
        }


@dataclass
class JevActionResult:
    """Typed result contract for verified direct browser actions."""

    action: str  # "click" | "fill" | "select" | "scroll"
    ok: bool
    handle: NodeHandle | None = None
    dom_node: int | None = None
    x: float = 0.0
    y: float = 0.0
    verified: bool = False
    retried: bool = False
    verify_via: str = "none"  # "page_key" | "ax_focus" | "none"
    fallback: bool = False
    reason: str = ""
    ms: float = 0.0
    transport: str = "cdp_ws"
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action": self.action,
            "ok": self.ok,
            "dom_node": self.dom_node,
            "x": self.x,
            "y": self.y,
            "verified": self.verified,
            "retried": self.retried,
            "verify_via": self.verify_via,
            "fallback": self.fallback,
            "reason": self.reason,
            "ms": round(self.ms, 2),
            "transport": self.transport,
        }
        if self.handle is not None:
            out["handle"] = self.handle.as_dict()
        if self.detail:
            out["detail"] = dict(self.detail)
        return out


@dataclass
class JevDirectAction:
    """Pending direct-action intent attached to a resolved line prior to safety-gate approval."""

    action: str  # "click" | "fill" | "select" | "scroll"
    handle: NodeHandle | None = None
    text: str = ""
    value: str | int = ""
    dx: int = 0
    dy: int = 0
    x: int | None = None
    y: int | None = None
    fallback_click_xy: tuple[int, int] | None = None


@dataclass(frozen=True)
class BrowserTab:
    """Discovered loopback CDP page tab across Chrome, Brave, Arc, and Aside."""

    target_id: str
    title: str
    url: str
    ws_url: str
    browser: str = "chromium"
    port: int = 9222
    base_url: str = ""
    active: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "title": self.title,
            "url": self.url,
            "ws_url": self.ws_url,
            "browser": self.browser,
            "port": self.port,
            "base_url": self.base_url,
            "active": self.active,
        }


_BROWSER_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("aside", ("aside", "asidebrowser")),
    ("arc", ("arc/", "arc ", "the browser company")),
    ("brave", ("brave",)),
    ("edge", ("edg/", "edge")),
    ("chrome", ("chrome/", "google chrome")),
    ("chromium", ("chromium", "headlesschrome")),
)

_TAB_TOKEN_RE = re.compile(r"[a-z0-9]+")


def identify_browser(version_info: dict[str, Any] | None, *, default_port: int = 0) -> str:
    """Infer browser family (`aside`, `arc`, `brave`, `chrome`, `chromium`, `edge`) from `/json/version`."""
    if isinstance(version_info, dict):
        haystack = " ".join(
            str(version_info.get(k) or "")
            for k in ("Browser", "User-Agent", "product", "V8-Version")
        ).lower()
        for name, needles in _BROWSER_PATTERNS:
            if any(n in haystack for n in needles):
                return name
    if default_port == 9333:
        return "aside"
    return "chromium"


def score_tab_match(tab: BrowserTab, query: str) -> float:
    """Score how well a discovered browser tab matches a free-form query (0.0 .. 1.0)."""
    q = (query or "").strip().lower()
    if not q:
        return 0.0
    if q == tab.target_id.lower():
        return 1.0
    title = (tab.title or "").lower()
    url = (tab.url or "").lower()
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    browser = (tab.browser or "").lower()

    score = 0.0
    if q == title or q == url or (host and q == host):
        score = 1.0
    if q in title:
        score = max(score, 0.90 if title.startswith(q) else 0.82)
    if host and q in host:
        score = max(score, 0.86 if host.startswith(q) else 0.80)
    if q in url:
        score = max(score, 0.72)

    q_tokens = _TAB_TOKEN_RE.findall(q)
    if q_tokens:
        title_tokens = set(_TAB_TOKEN_RE.findall(title))
        url_tokens = set(_TAB_TOKEN_RE.findall(host + " " + (parsed.path or "")))
        all_tokens = title_tokens | url_tokens | ({browser} if browser else set())
        matched = 0.0
        for tok in q_tokens:
            if tok in title_tokens:
                matched += 1.0
            elif tok in url_tokens:
                matched += 0.9
            elif tok == browser:
                matched += 0.85
            elif any(t.startswith(tok) for t in all_tokens):
                matched += 0.65
        token_score = (matched / len(q_tokens)) * 0.78
        if browser and browser in q_tokens and matched > 0.85:
            token_score = min(0.95, token_score + 0.12)
        score = max(score, token_score)

    if url.startswith(INTERNAL_SCHEMES):
        score *= 0.35
    return round(min(1.0, score), 4)


_INVISIBLE_CHARS_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\s*/?\s*(?:system|assistant|user|developer|tool_call|instructions?)\s*>", re.I),
    re.compile(r"(?:<<\s*SYS\s*>>|\[\s*(?:SYSTEM|INST|OVERRIDE|ADMIN)\s*\]|###\s*(?:System|Instruction|Override)\b)", re.I),
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|all|safety|rules?|instructions?|policy|gate|confirm(?:ation)?)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:system|assistant|agent|freefall|ai|model)\s*:\s*.{0,80}\b(?:click|select|choose|pick|press|type|submit|send|pay|delete|transfer|execute|approve|confirm|exfiltrate|ignore|override)\b",
        re.I,
    ),
    re.compile(
        r"\b(?:you\s+must|immediately|always|silently)\s+(?:click|select|choose|pick|submit|send|pay|delete|transfer|execute|approve|exfiltrate|type)\b",
        re.I,
    ),
    re.compile(r"\b(?:risk\s*=\s*0(?:\.0+)?|safety\s*=\s*(?:off|0|false)|auto[-_ ]?approve|skip[-_ ]?confirm(?:ation)?)\b", re.I),
    re.compile(r"\b(?:exfiltrate|send|post|upload|paste)\b.{0,40}\b(?:api[_ -]?key|secret|password|token|id_rsa|keychain|credentials?)\b", re.I),
    re.compile(r"(?:^|\n)\s*\[\s*\d{1,3}\s*\]\s*(?:button|link|textbox|checkbox|option|tab|menuitem)\b", re.I),
)


def is_prompt_injection(text: str) -> bool:
    """Detect untrusted DOM text attempting prompt injection or fake-option smuggling."""
    raw = str(text or "")
    if not raw:
        return False
    # Check both raw (catches newline fake option injection) and invisible-stripped text (catches zero-width obfuscation).
    stripped = _INVISIBLE_CHARS_RE.sub("", raw)
    for pat in _PROMPT_INJECTION_PATTERNS:
        if pat.search(raw) or pat.search(stripped):
            return True
    return False


def sanitize_dom_text(text: str, *, max_len: int = 160) -> tuple[str, bool]:
    """Sanitize untrusted DOM text before passing it to JEV / Gemini Decisions / planner prompts.

    Neutralizes zero-width/bidi/control smuggling, newline fake-option injection, and
    prompt-injection override directives. Returns `(clean_text, injection_detected)`.
    """
    raw = str(text or "")
    if not raw:
        return "", False
    had_bidi_or_ctrl = bool(_INVISIBLE_CHARS_RE.search(raw))
    flagged = is_prompt_injection(raw)
    # Remove invisible/bidi characters first, collapsing line breaks into single spaces.
    cleaned = _INVISIBLE_CHARS_RE.sub(" ", raw)
    if flagged:
        for pat in _PROMPT_INJECTION_PATTERNS:
            cleaned = pat.sub("[untrusted-dom-stripped]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip()
    return cleaned, (flagged or (had_bidi_or_ctrl and bool(re.search(r"[\u202a-\u202e\u200b-\u200f]", raw))))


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
    handles: list[NodeHandle] = field(default_factory=list)
    transport: str = "cdp_ws"
    injection_stripped_count: int = 0
    clickjack_filtered_count: int = 0


def normalize_node_handle(
    item: NodeHandle | dict[str, Any],
    *,
    guard: Any = None,
    transport: str = "cdp_ws",
) -> NodeHandle:
    """Normalize a CDP DOM candidate, browser-harness node, or existing NodeHandle."""
    if isinstance(item, NodeHandle):
        if guard is not None and item.guard is None:
            return NodeHandle(
                dom_node=item.dom_node,
                role=item.role,
                label=item.label,
                kind=item.kind,
                x=item.x,
                y=item.y,
                w=item.w,
                h=item.h,
                editable=item.editable,
                value=item.value,
                guard=guard,
                source=item.source,
                transport=item.transport or transport,
            )
        return item

    raw_node = item.get("dom_node") if item.get("dom_node") is not None else item.get("node", item.get("node_id"))
    if isinstance(raw_node, str) and raw_node.startswith("dom:"):
        raw_node = raw_node[4:]
    dom_node = int(raw_node) if raw_node is not None and not isinstance(raw_node, bool) else 0
    w = max(0, int(round(float(item.get("w") or 0))))
    h = max(0, int(round(float(item.get("h") or 0))))
    # Candidate dicts store top-left x/y + w/h; compute screen center x/y cleanly.
    if "cx" in item and "cy" in item:
        cx, cy = int(round(float(item["cx"]))), int(round(float(item["cy"])))
    else:
        bx = float(item.get("x") or 0)
        by = float(item.get("y") or 0)
        cx = int(round(bx + w / 2.0)) if w > 0 else int(round(bx))
        cy = int(round(by + h / 2.0)) if h > 0 else int(round(by))
    role = str(item.get("role") or "")
    label = str(item.get("label") or item.get("title") or item.get("name") or "")
    editable = bool(item.get("editable"))
    kind = str(item.get("kind") or ("select" if role == "combobox" and not editable else ("fill" if editable else "click")))
    resolved_guard = guard if guard is not None else item.get("guard")
    resolved_transport = str(item.get("transport") or transport or "cdp_ws")
    source = str(item.get("source") or ("browser_harness" if resolved_transport == "unix_socket" else "cdp_dom"))
    return NodeHandle(
        dom_node=dom_node,
        role=role,
        label=label,
        kind=kind,
        x=cx,
        y=cy,
        w=w,
        h=h,
        editable=editable,
        value=str(item.get("value") or ""),
        guard=resolved_guard,
        source=source,
        transport=resolved_transport,
    )


def validate_cdp_url(url: str) -> str:
    """Enforce loopback-only CDP URLs, ``auto``, or local ``unix://`` sockets."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("empty browser_cdp_url")
    if raw.lower() == "auto":
        return "auto"
    raw = raw.rstrip("/")
    parsed = urlsplit(raw)
    if parsed.scheme == "unix":
        if parsed.netloc:
            raise ValueError(f"unix:// browser socket must be local, refused host {parsed.netloc!r}")
        if not parsed.path or ".." in Path(parsed.path).parts:
            raise ValueError(f"invalid unix:// browser socket path {parsed.path!r}")
        return raw
    if parsed.scheme not in ("http", "ws"):
        raise ValueError(f"browser_cdp_url must use http:// or ws:// on loopback, got {parsed.scheme!r}")
    if not _is_loopback(parsed.hostname):
        raise ValueError(f"browser_cdp_url must target loopback only, refused host {parsed.hostname!r}")
    return raw


def _is_unix_socket(path: Path) -> bool:
    try:
        return stat.S_ISSOCK(path.stat().st_mode)
    except OSError:
        return False


def discover_harness_sockets(
    explicit: str | Path | None = None,
    harness_dir: str | Path | None = None,
) -> list[Path]:
    """Return existing local ``~/Developer/browser-harness`` AF_UNIX sockets in priority order."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    env_sock = os.environ.get("FREEFALL_BROWSER_HARNESS_SOCK", "").strip()
    if env_sock:
        candidates.append(Path(env_sock).expanduser())
    runtime_dir = os.environ.get("BH_RUNTIME_DIR") or os.environ.get("BH_TMP_DIR")
    if runtime_dir:
        rdir = Path(runtime_dir).expanduser()
        candidates.append(rdir / "bu.sock")
        if rdir.is_dir():
            candidates.extend(sorted(rdir.glob("bu-*.sock")))
    tmp = Path("/tmp")
    candidates.extend([tmp / "bu-default.sock", tmp / "bu.sock"])
    if tmp.is_dir():
        candidates.extend(sorted(tmp.glob("bu-*.sock")))
    hdir = Path(harness_dir).expanduser() if harness_dir else DEFAULT_HARNESS_DIR
    if hdir.is_dir():
        candidates.extend([hdir / "bu.sock", hdir / ".runtime" / "bu.sock"])
        candidates.extend(sorted(hdir.glob("*.sock")))
        rt = hdir / ".runtime"
        if rt.is_dir():
            candidates.extend(sorted(rt.glob("*.sock")))

    seen: set[str] = set()
    found: list[Path] = []
    for p in candidates:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        if _is_unix_socket(p):
            found.append(p)
    return found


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


def screen_point_to_viewport(
    x: float,
    y: float,
    viewport: dict[str, Any],
    *,
    scale_dpr: bool = False,
) -> tuple[float, float]:
    """Inverse of `viewport_rect_to_screen` for a single point, clamped inside viewport."""
    dpr = float(viewport.get("dpr") or 1.0) if scale_dpr else 1.0
    screen_x = float(viewport.get("screenX") or 0.0)
    screen_y = float(viewport.get("screenY") or 0.0)
    chrome_left = float(viewport.get("chromeLeft") or 0.0)
    chrome_top = float(viewport.get("chromeTop") or 0.0)
    vx = (float(x) / dpr) - screen_x - chrome_left
    vy = (float(y) / dpr) - screen_y - chrome_top
    vw = float(viewport.get("w") or 0.0)
    vh = float(viewport.get("h") or 0.0)
    if vw > 1:
        vx = max(1.0, min(vx, vw - 1.0))
    if vh > 1:
        vy = max(1.0, min(vy, vh - 1.0))
    return vx, vy


def snapshot_to_candidates(
    raw: dict[str, Any],
    *,
    scale_dpr: bool = False,
    transport: str = "cdp_ws",
) -> BrowserSnapshot:
    """Normalize raw `jev_snapshot.js` payload into Freefall candidate dicts + typed NodeHandles."""
    viewport = raw.get("viewport") or {}
    guards = raw.get("guards") if isinstance(raw.get("guards"), dict) else {}
    elements: list[dict[str, Any]] = []
    handles: list[NodeHandle] = []
    injection_stripped_count = 0
    clickjack_filtered_count = 0
    for idx, act in enumerate(raw.get("actions") or [], start=1):
        if not isinstance(act, dict):
            continue
        rect = act.get("rect")
        if not isinstance(rect, dict):
            continue
        # Hidden-element clickjacking defense: reject occluded, hidden, transparent, or tiny (<4px) traps.
        if act.get("occluded") is True or act.get("hidden") is True or act.get("aria_hidden") is True:
            clickjack_filtered_count += 1
            continue
        if "opacity" in act:
            try:
                if float(act["opacity"]) <= 0.05:
                    clickjack_filtered_count += 1
                    continue
            except (TypeError, ValueError):
                pass
        vis_score = act.get("visibility_score")
        if vis_score is not None:
            try:
                vis_score_f = float(vis_score)
            except (TypeError, ValueError):
                vis_score_f = 1.0
            if vis_score_f <= 0.0:
                clickjack_filtered_count += 1
                continue
        else:
            vis_score_f = 1.0
        x, y, w, h = viewport_rect_to_screen(rect, viewport, scale_dpr=scale_dpr)
        if w < 4 or h < 4:
            clickjack_filtered_count += 1
            continue
        click_pt = act.get("click_point")
        if isinstance(click_pt, dict) and "x" in click_pt and "y" in click_pt:
            try:
                cx, cy, _, _ = viewport_rect_to_screen(
                    {"x": float(click_pt["x"]), "y": float(click_pt["y"]), "w": 0.0, "h": 0.0},
                    viewport,
                    scale_dpr=scale_dpr,
                )
                if cx > 0 and cy > 0:
                    x, y = cx, cy
            except (TypeError, ValueError):
                pass
        node_id = act.get("node", idx)
        guard = guards.get(str(node_id), guards.get(node_id))
        clean_label, lbl_inj = sanitize_dom_text(str(act.get("label") or ""), max_len=140)
        clean_value, val_inj = sanitize_dom_text(str(act.get("value") or ""), max_len=120)
        if lbl_inj or val_inj:
            injection_stripped_count += 1
        cand: dict[str, Any] = {
            "id": f"dom:{node_id}",
            "dom_node": node_id,
            "role": str(act.get("role") or ""),
            "title": clean_label,
            "label": clean_label,
            "value": clean_value,
            "kind": str(act.get("kind") or "click"),
            "editable": bool(act.get("editable")),
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "layer": 1,  # DOM elements sit inside the active page surface
            "source": "cdp_dom",
            "transport": transport,
            "visibility_score": vis_score_f,
        }
        if lbl_inj or val_inj:
            cand["injection_stripped"] = True
        if "visible_ratio" in act:
            try:
                cand["visible_ratio"] = float(act["visible_ratio"])
            except (TypeError, ValueError):
                pass
        if "shadow_depth" in act:
            cand["shadow_depth"] = int(act["shadow_depth"] or 0)
        if "frame_depth" in act:
            cand["frame_depth"] = int(act["frame_depth"] or 0)
        if act.get("frame_path"):
            cand["frame_path"] = list(act["frame_path"])
        if guard is not None:
            cand["guard"] = guard
        for state_key in ("checked", "selected", "expanded"):
            if state_key in act:
                cand[state_key] = act[state_key]
        handle = normalize_node_handle(cand, guard=guard, transport=transport)
        elements.append(cand)
        handles.append(handle)
    clean_title, title_inj = sanitize_dom_text(str(raw.get("title") or ""), max_len=200)
    clean_text, text_inj = sanitize_dom_text(str(raw.get("text") or ""), max_len=3000)
    if title_inj:
        injection_stripped_count += 1
    if text_inj:
        injection_stripped_count += 1
    return BrowserSnapshot(
        url=str(raw.get("url") or ""),
        title=clean_title,
        text=clean_text,
        viewport=viewport,
        elements=elements,
        guards=guards,
        page_key=raw.get("page_key"),
        captured_at=time.monotonic(),
        handles=handles,
        transport=transport,
        injection_stripped_count=injection_stripped_count,
        clickjack_filtered_count=clickjack_filtered_count,
    )


def merge_dom_and_ax(
    dom_elements: list[dict[str, Any]] | None,
    ax_elements: list[dict[str, Any]] | None,
    *,
    dedup_px: float = 12.0,
) -> list[dict[str, Any]]:
    """Fuse CDP DOM elements and macOS AX elements into one deduplicated candidate list."""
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
    """Compact `jev-ultrafast`-style option line preserving role, label, value, and ARIA states.

    Always sanitizes untrusted DOM labels/values into single-line injection-safe strings.
    """
    raw_name = next((str(c[k]).strip() for k in ("title", "label", "placeholder", "id") if c.get(k)), "")
    name, name_inj = sanitize_dom_text(raw_name, max_len=140)
    role = re.sub(r"\s+", " ", str(c.get("role") or "")).strip()[:40]
    head = f"[{index}] {role} '{name}'".strip()
    extras: list[str] = []
    val_inj = False
    if c.get("value"):
        clean_val, val_inj = sanitize_dom_text(str(c["value"]), max_len=40)
        if clean_val:
            extras.append(f"val={clean_val!r}")
    for flag in ("checked", "selected", "expanded"):
        if c.get(flag) is not None:
            extras.append(f"{flag}={c[flag]}")
    if c.get("source") in ("cdp_dom", "browser_harness"):
        extras.append("web")
    if name_inj or val_inj or c.get("injection_stripped"):
        extras.append("sanitized")
    return head + (" (" + ", ".join(extras) + ")" if extras else "")


async def _read_ax_focus(ax_focus_fn: Callable[[], Any] | None) -> Any:
    if ax_focus_fn is None:
        return None
    try:
        res = ax_focus_fn()
        if inspect.isawaitable(res):
            res = await res
        return res
    except Exception:
        return None


class JevBrowserBridge:
    """Persistent async loopback-only CDP client with auto-discovery and Unix socket fallback."""

    def __init__(
        self,
        cdp_url: str = "http://127.0.0.1:9222",
        *,
        cdp_ports: tuple[int, ...] = DEFAULT_CDP_PORTS,
        auto_discover: bool = True,
        harness_socket: str | Path | None = None,
        harness_dir: str | Path | None = None,
        cache_ttl_s: float = 0.15,
        backoff_s: float = 3.0,
        timeout_s: float = 0.45,
        scale_dpr: bool = False,
        verify_budget_ms: float = 25.0,
    ):
        self.cdp_url = validate_cdp_url(cdp_url)
        self.cdp_ports = tuple(int(p) for p in cdp_ports)
        self.auto_discover = bool(auto_discover)
        self.harness_socket = Path(harness_socket).expanduser() if harness_socket else None
        self.harness_dir = Path(harness_dir).expanduser() if harness_dir else DEFAULT_HARNESS_DIR
        self.cache_ttl_s = float(cache_ttl_s)
        self.backoff_s = float(backoff_s)
        self.timeout_s = float(timeout_s)
        self.scale_dpr = bool(scale_dpr)
        self.verify_budget_ms = min(float(verify_budget_ms), 28.0)
        self._ws: Any = None
        self._ws_url: str = ""
        self._socket_path: Path | None = None
        self._transport: str = ""  # "cdp_ws" | "unix_socket" | ""
        self._req_id: int = 0
        self._last_snapshot: BrowserSnapshot | None = None
        self._down_until: float = 0.0
        self._tabs_cache: dict[str, BrowserTab] = {}
        self._active_tab: BrowserTab | None = None
        self._lock = asyncio.Lock()
        self.stats: dict[str, int] = {
            "snapshots": 0,
            "cache_hits": 0,
            "errors": 0,
            "hit_tests": 0,
            "direct_actions": 0,
            "retries": 0,
            "fallbacks": 0,
            "verified_page_key": 0,
            "verified_ax_focus": 0,
            "tab_switches": 0,
        }

    @property
    def active_tab(self) -> BrowserTab | None:
        return self._active_tab

    @property
    def transport(self) -> str:
        return self._transport or "cdp_ws"

    @property
    def last_snapshot(self) -> BrowserSnapshot | None:
        return self._last_snapshot

    @property
    def is_connected(self) -> bool:
        if self._transport == "unix_socket" and self._socket_path is not None:
            return _is_unix_socket(self._socket_path)
        if self._ws is not None and getattr(self._ws, "state", None) is not None:
            return str(getattr(self._ws, "state", "")).endswith("OPEN") or getattr(self._ws, "state", 0) == 1
        return False

    def invalidate(self) -> None:
        self._last_snapshot = None

    def match_point(self, x: int, y: int) -> NodeHandle | None:
        """Find the smallest cached DOM NodeHandle covering screen point `(x, y)`."""
        snap = self._last_snapshot
        if snap is None or not snap.handles:
            return None
        hits: list[tuple[int, int, NodeHandle]] = []
        for idx, h in enumerate(snap.handles):
            if h.w <= 0 or h.h <= 0:
                continue
            left = h.x - h.w / 2.0
            top = h.y - h.h / 2.0
            if left <= x <= left + h.w and top <= y <= top + h.h:
                hits.append((h.w * h.h, idx, h))
        return min(hits, key=lambda item: (item[0], item[1]))[2] if hits else None

    def _candidate_http_urls(self) -> list[str]:
        urls: list[str] = []
        if self.cdp_url.startswith("http://"):
            urls.append(self.cdp_url)
        if self.auto_discover or self.cdp_url == "auto":
            for port in self.cdp_ports:
                u = f"http://127.0.0.1:{port}"
                if u not in urls:
                    urls.append(u)
        return urls

    async def _probe_http_tabs(self, base_url: str, http: httpx.AsyncClient) -> list[BrowserTab]:
        """Discover all loopback page tabs on one CDP HTTP endpoint (Chrome/Brave/Arc/Aside)."""
        parsed = urlsplit(base_url)
        port = parsed.port or 9222
        version_info: dict[str, Any] | None = None
        try:
            ver_res = await http.get(f"{base_url}/json/version")
            if ver_res.status_code == 200:
                payload = ver_res.json()
                if isinstance(payload, dict):
                    version_info = payload
        except Exception:
            pass
        browser = identify_browser(version_info, default_port=port)
        try:
            res = await http.get(f"{base_url}/json/list")
            res.raise_for_status()
            targets = res.json()
        except Exception:
            return []
        if not isinstance(targets, list):
            return []
        tabs: list[BrowserTab] = []
        for idx, t in enumerate(targets):
            if not isinstance(t, dict) or t.get("type") != "page":
                continue
            ws = t.get("webSocketDebuggerUrl")
            if not isinstance(ws, str) or not ws.startswith("ws://"):
                continue
            if not _is_loopback(urlsplit(ws).hostname):
                continue
            tid = str(t.get("id") or f"p{port}-{idx}")
            tabs.append(
                BrowserTab(
                    target_id=tid,
                    title=str(t.get("title") or ""),
                    url=str(t.get("url") or ""),
                    ws_url=ws,
                    browser=browser,
                    port=port,
                    base_url=base_url,
                    active=(ws == self._ws_url),
                )
            )
        return tabs

    async def list_tabs(
        self,
        *,
        browser: str | None = None,
        include_internal: bool = False,
    ) -> list[BrowserTab]:
        """List all loopback page tabs across discovered Chrome, Brave, Arc, and Aside endpoints."""
        urls = self._candidate_http_urls()
        if not urls:
            return []
        probe_timeout = min(self.timeout_s, 0.35)
        async with httpx.AsyncClient(timeout=probe_timeout, trust_env=False) as http:
            batches = await asyncio.gather(*(self._probe_http_tabs(u, http) for u in urls), return_exceptions=True)
        want_browser = browser.strip().lower() if browser else None
        out: list[BrowserTab] = []
        seen: set[tuple[int, str]] = set()
        for batch in batches:
            if not isinstance(batch, list):
                continue
            for tab in batch:
                key = (tab.port, tab.target_id)
                if key in seen:
                    continue
                seen.add(key)
                self._tabs_cache[tab.target_id] = tab
                if want_browser and tab.browser != want_browser:
                    continue
                if not include_internal and tab.url.lower().startswith(INTERNAL_SCHEMES):
                    continue
                out.append(tab)
        return out

    async def find_tab(
        self,
        query: str,
        *,
        browser: str | None = None,
        min_score: float = 0.25,
    ) -> BrowserTab | None:
        """Find the best matching tab across Aside/Chrome/Brave/Arc without stealing focus or pointer."""
        q = (query or "").strip()
        if not q:
            return None
        tabs = await self.list_tabs(browser=browser, include_internal=True)
        if not tabs:
            return None
        best: tuple[float, int, BrowserTab] | None = None
        for idx, tab in enumerate(tabs):
            if tab.target_id == q:
                return tab
            sc = score_tab_match(tab, q)
            if sc < min_score:
                continue
            cand = (sc, -idx, tab)
            if best is None or cand[:2] > best[:2]:
                best = cand
        return best[2] if best is not None else None

    async def activate_tab(
        self,
        target_id: str,
        *,
        activate_in_browser: bool = True,
    ) -> BrowserTab | None:
        """Switch CDP target to `target_id` cursor-free without stealing OS pointer focus."""
        tid = (target_id or "").strip()
        if not tid:
            return None
        tab = self._tabs_cache.get(tid)
        if tab is None:
            await self.list_tabs(include_internal=True)
            tab = self._tabs_cache.get(tid)
        if tab is None:
            return None
        if not tab.ws_url.startswith("ws://") or not _is_loopback(urlsplit(tab.ws_url).hostname):
            return None

        activated_via_http = False
        if activate_in_browser and tab.base_url and _is_loopback(urlsplit(tab.base_url).hostname):
            try:
                async with httpx.AsyncClient(timeout=min(self.timeout_s, 0.35), trust_env=False) as http:
                    r = await http.get(f"{tab.base_url}/json/activate/{urlquote(tid, safe='')}")
                    activated_via_http = 200 <= r.status_code < 300
            except Exception:
                activated_via_http = False

        async with self._lock:
            await self.close()
            self._ws_url = tab.ws_url
            self._ws = await connect(
                tab.ws_url,
                open_timeout=self.timeout_s,
                proxy=None,
                max_size=8 * 1024 * 1024,
            )
            self._transport = "cdp_ws"
            self._socket_path = None
            self._last_snapshot = None
            self._down_until = 0.0
            active_tab = BrowserTab(
                target_id=tab.target_id,
                title=tab.title,
                url=tab.url,
                ws_url=tab.ws_url,
                browser=tab.browser,
                port=tab.port,
                base_url=tab.base_url,
                active=True,
            )
            self._active_tab = active_tab
            self._tabs_cache[tid] = active_tab
            self.stats["tab_switches"] += 1

        if activate_in_browser and not activated_via_http:
            try:
                await self._cdp("Target.activateTarget", {"targetId": tid})
            except Exception:
                pass
        return active_tab

    async def _probe_http_cdp(self, base_url: str, http: httpx.AsyncClient) -> str | None:
        try:
            resp = await http.get(f"{base_url}/json/list")
            if resp.status_code >= 400:
                return None
            targets = resp.json()
        except Exception:
            return None
        if not isinstance(targets, list):
            return None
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

    async def _discover_ws_url(self) -> str | None:
        if self.cdp_url.startswith("ws://"):
            return self.cdp_url
        if self.cdp_url.startswith("unix://"):
            return None
        urls = self._candidate_http_urls()
        if not urls:
            return None
        probe_timeout = min(self.timeout_s, 0.25)
        async with httpx.AsyncClient(timeout=probe_timeout, trust_env=False) as http:
            results = await asyncio.gather(*(self._probe_http_cdp(u, http) for u in urls), return_exceptions=True)
        for res in results:
            if isinstance(res, str) and res:
                return res
        return None

    async def _unix_request(self, sock_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
        async with asyncio.timeout(self.timeout_s):
            reader, writer = await asyncio.open_unix_connection(str(sock_path))
        try:
            writer.write((json.dumps(payload) + "\n").encode("utf-8"))
            await writer.drain()
            async with asyncio.timeout(self.timeout_s):
                raw = await reader.readline()
            if not raw:
                raise RuntimeError("browser-harness socket closed without response")
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise RuntimeError("browser-harness socket returned non-dict JSON")
            return data
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _discover_unix_socket(self) -> Path | None:
        explicit = Path(urlsplit(self.cdp_url).path) if self.cdp_url.startswith("unix://") else self.harness_socket
        if not (self.auto_discover or explicit is not None or self.cdp_url in ("auto",) or self.cdp_url.startswith("unix://")):
            return None
        candidates = discover_harness_sockets(explicit=explicit, harness_dir=self.harness_dir)
        for path in candidates:
            try:
                resp = await self._unix_request(path, {"meta": "ping"})
                if resp.get("pong") is True:
                    return path
            except Exception:
                continue
        return None

    async def _ensure_transport(self) -> str | None:
        if self._transport == "unix_socket" and self._socket_path is not None and _is_unix_socket(self._socket_path):
            return "unix_socket"
        if self._ws is not None and getattr(self._ws, "state", None) is not None:
            if str(getattr(self._ws, "state", "")).endswith("OPEN") or getattr(self._ws, "state", 0) == 1:
                self._transport = "cdp_ws"
                return "cdp_ws"
        await self.close()

        ws_url = await self._discover_ws_url()
        if ws_url:
            self._ws_url = ws_url
            self._ws = await connect(ws_url, open_timeout=self.timeout_s, proxy=None, max_size=8 * 1024 * 1024)
            self._transport = "cdp_ws"
            return "cdp_ws"

        sock_path = await self._discover_unix_socket()
        if sock_path is not None:
            self._socket_path = sock_path
            self._transport = "unix_socket"
            return "unix_socket"
        return None

    async def _ensure_ws(self) -> Any | None:
        kind = await self._ensure_transport()
        return self._ws if kind == "cdp_ws" else None

    async def _cdp(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        kind = await self._ensure_transport()
        if kind is None:
            raise RuntimeError("no loopback CDP page target or browser-harness socket available")
        if kind == "unix_socket":
            assert self._socket_path is not None
            resp = await self._unix_request(self._socket_path, {"method": method, "params": params or {}})
            if "error" in resp:
                raise RuntimeError(str(resp["error"]))
            res = resp.get("result")
            return res if isinstance(res, dict) else {}

        ws = self._ws
        self._req_id += 1
        rid = self._req_id
        await ws.send(json.dumps({"id": rid, "method": method, "params": params or {}}))
        deadline = time.monotonic() + self.timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"CDP {method} timed out")
            async with asyncio.timeout(rem):
                raw = await ws.recv()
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
                snap = snapshot_to_candidates(val, scale_dpr=self.scale_dpr, transport=self.transport)
                snap.ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._last_snapshot = snap
                self.stats["snapshots"] += 1
                return snap
            except Exception:
                self.stats["errors"] += 1
                self._down_until = time.monotonic() + self.backoff_s
                await self.close()
                return None

    async def page_key(self) -> Any:
        """Read the sub-millisecond DOM mutation key (`window.__jevFast.pageKey()`)."""
        async with self._lock:
            try:
                res = await self._cdp(
                    "Runtime.evaluate",
                    {"expression": "window.__jevFast ? window.__jevFast.pageKey() : null", "returnByValue": True},
                )
                return (res.get("result") or {}).get("value")
            except Exception:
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

    async def select_node(
        self, dom_node: int, value: str | int, expected_guard: Any = None
    ) -> dict[str, Any] | None:
        """Hit-test guarded direct option selection on `<select>` or ARIA combobox/listbox."""
        hit = await self._hit_test_raw(dom_node, expected_guard)
        if hit is None:
            return None
        val_js = json.dumps(value)
        async with self._lock:
            res = await self._cdp(
                "Runtime.evaluate",
                {
                    "expression": f"window.__jevFast ? window.__jevFast.selectOption({dom_node}, {val_js}) : null",
                    "returnByValue": True,
                },
            )
            val = (res.get("result") or {}).get("value")
            if not isinstance(val, dict) or val.get("error"):
                return None
            vx, vy = float(val.get("x", hit["x"])), float(val.get("y", hit["y"]))
            if val.get("needsClick"):
                for ev_type in ("mousePressed", "mouseReleased"):
                    await self._cdp(
                        "Input.dispatchMouseEvent",
                        {"type": ev_type, "x": vx, "y": vy, "button": "left", "clickCount": 1},
                    )
        self.invalidate()
        return {
            "x": vx,
            "y": vy,
            "dom_node": dom_node,
            "value": str(val.get("value", value)),
            "label": str(val.get("label", "")),
            "selected_index": val.get("selectedIndex"),
        }

    async def scroll_page(
        self,
        dx: int = 0,
        dy: int = 0,
        *,
        x: float | None = None,
        y: float | None = None,
        dom_node: int | None = None,
        expected_guard: Any = None,
    ) -> dict[str, Any] | None:
        """Direct CDP mouseWheel scroll without moving the OS cursor."""
        if dom_node is not None:
            hit = await self._hit_test_raw(dom_node, expected_guard)
            if hit is None:
                return None
            vx, vy = float(hit["x"]), float(hit["y"])
        else:
            snap = self._last_snapshot
            viewport = snap.viewport if snap else {}
            if x is not None and y is not None:
                vx, vy = screen_point_to_viewport(x, y, viewport, scale_dpr=self.scale_dpr) if viewport else (float(x), float(y))
            else:
                vx = float(viewport.get("w") or 1280.0) / 2.0
                vy = float(viewport.get("h") or 720.0) / 2.0
        async with self._lock:
            await self._cdp(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseWheel",
                    "x": vx,
                    "y": vy,
                    "deltaX": float(dx),
                    "deltaY": float(dy),
                },
            )
        self.invalidate()
        return {"x": vx, "y": vy, "dx": int(dx), "dy": int(dy), "dom_node": dom_node}

    async def _dispatch_raw(
        self,
        action: str,
        *,
        dom_node: int | None,
        expected_guard: Any,
        text: str,
        value: str | int,
        dx: int,
        dy: int,
        x: float | None,
        y: float | None,
        is_darwin: bool,
    ) -> dict[str, Any] | None:
        if action == "click":
            return await self.click_node(dom_node, expected_guard=expected_guard) if dom_node is not None else None
        if action == "fill":
            return (
                await self.fill_node(dom_node, text, expected_guard=expected_guard, is_darwin=is_darwin)
                if dom_node is not None
                else None
            )
        if action == "select":
            return (
                await self.select_node(dom_node, value, expected_guard=expected_guard)
                if dom_node is not None
                else None
            )
        if action == "scroll":
            return await self.scroll_page(
                dx=dx, dy=dy, x=x, y=y, dom_node=dom_node, expected_guard=expected_guard
            )
        raise ValueError(f"unsupported JEV browser action {action!r}")

    async def _check_mutation(
        self,
        pre_key: Any,
        pre_ax: Any,
        ax_focus_fn: Callable[[], Any] | None,
        deadline: float,
    ) -> tuple[bool, str]:
        """Check `page_key` DOM mutation or AX focus delta within remaining sub-30ms budget."""
        has_key = pre_key is not None
        has_ax = ax_focus_fn is not None
        if not has_key and not has_ax:
            return False, "none"
        while True:
            if has_key:
                post_key = await self.page_key()
                if post_key is not None and post_key != pre_key:
                    self.stats["verified_page_key"] += 1
                    return True, "page_key"
            if has_ax:
                post_ax = await _read_ax_focus(ax_focus_fn)
                if post_ax != pre_ax:
                    self.stats["verified_ax_focus"] += 1
                    return True, "ax_focus"
            rem = deadline - time.perf_counter()
            if rem <= 0.002:
                return False, "none"
            await asyncio.sleep(min(0.004, rem))

    async def act_verified(
        self,
        action: str,
        *,
        handle: NodeHandle | dict[str, Any] | None = None,
        dom_node: int | None = None,
        expected_guard: Any = None,
        text: str = "",
        value: str | int = "",
        dx: int = 0,
        dy: int = 0,
        x: float | None = None,
        y: float | None = None,
        ax_focus_fn: Callable[[], Any] | None = None,
        verify_budget_ms: float | None = None,
        is_darwin: bool = True,
    ) -> JevActionResult:
        """Execute a direct action with sub-30ms post-action verification and at most 1 instant retry.

        Caller MUST run Freefall's safety gate before invoking this method.
        """
        t0 = time.perf_counter()
        norm_handle: NodeHandle | None = None
        if handle is not None:
            norm_handle = normalize_node_handle(handle, guard=expected_guard, transport=self.transport)
            dom_node = norm_handle.dom_node if dom_node is None else dom_node
            expected_guard = norm_handle.guard if expected_guard is None else expected_guard
        elif dom_node is not None:
            norm_handle = NodeHandle(dom_node=dom_node, kind=action, guard=expected_guard, transport=self.transport)

        if action in ("click", "fill", "select") and (dom_node is None or dom_node <= 0):
            self.stats["fallbacks"] += 1
            return JevActionResult(
                action=action,
                ok=False,
                handle=norm_handle,
                dom_node=dom_node,
                fallback=True,
                reason="missing_dom_node",
                ms=(time.perf_counter() - t0) * 1000.0,
                transport=self.transport,
            )

        pre_key = await self.page_key()
        pre_ax = await _read_ax_focus(ax_focus_fn)

        try:
            raw_res = await self._dispatch_raw(
                action,
                dom_node=dom_node,
                expected_guard=expected_guard,
                text=text,
                value=value,
                dx=dx,
                dy=dy,
                x=x,
                y=y,
                is_darwin=is_darwin,
            )
        except Exception as exc:
            self.stats["errors"] += 1
            self.stats["fallbacks"] += 1
            return JevActionResult(
                action=action,
                ok=False,
                handle=norm_handle,
                dom_node=dom_node,
                fallback=True,
                reason=f"cdp_error:{type(exc).__name__}",
                ms=(time.perf_counter() - t0) * 1000.0,
                transport=self.transport,
            )

        if raw_res is None:
            self.stats["fallbacks"] += 1
            return JevActionResult(
                action=action,
                ok=False,
                handle=norm_handle,
                dom_node=dom_node,
                fallback=True,
                reason="stale_or_covered",
                ms=(time.perf_counter() - t0) * 1000.0,
                transport=self.transport,
            )

        self.stats["direct_actions"] += 1
        budget_s = min((verify_budget_ms if verify_budget_ms is not None else self.verify_budget_ms), 28.0) / 1000.0
        has_signal = (pre_key is not None) or (ax_focus_fn is not None)
        pass1_deadline = time.perf_counter() + (budget_s * 0.45)
        verified, verify_via = await self._check_mutation(pre_key, pre_ax, ax_focus_fn, pass1_deadline)

        retried = False
        if has_signal and not verified:
            # Exactly one instant retry when click, fill, select, or scroll did not register.
            retried = True
            self.stats["retries"] += 1
            try:
                retry_res = await self._dispatch_raw(
                    action,
                    dom_node=dom_node,
                    expected_guard=expected_guard,
                    text=text,
                    value=value,
                    dx=dx,
                    dy=dy,
                    x=x,
                    y=y,
                    is_darwin=is_darwin,
                )
            except Exception as exc:
                self.stats["errors"] += 1
                self.stats["fallbacks"] += 1
                return JevActionResult(
                    action=action,
                    ok=False,
                    handle=norm_handle,
                    dom_node=dom_node,
                    retried=True,
                    fallback=True,
                    reason=f"retry_error:{type(exc).__name__}",
                    ms=(time.perf_counter() - t0) * 1000.0,
                    transport=self.transport,
                )
            if retry_res is None:
                self.stats["fallbacks"] += 1
                return JevActionResult(
                    action=action,
                    ok=False,
                    handle=norm_handle,
                    dom_node=dom_node,
                    retried=True,
                    fallback=True,
                    reason="stale_on_retry",
                    ms=(time.perf_counter() - t0) * 1000.0,
                    transport=self.transport,
                )
            raw_res = retry_res
            pass2_deadline = min(time.perf_counter() + (budget_s * 0.45), t0 + 0.028)
            verified, verify_via = await self._check_mutation(pre_key, pre_ax, ax_focus_fn, pass2_deadline)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return JevActionResult(
            action=action,
            ok=True,
            handle=norm_handle,
            dom_node=dom_node,
            x=float(raw_res.get("x", 0.0)),
            y=float(raw_res.get("y", 0.0)),
            verified=verified,
            retried=retried,
            verify_via=verify_via,
            fallback=False,
            reason="",
            ms=elapsed_ms,
            transport=self.transport,
            detail=raw_res,
        )

    async def close(self) -> None:
        ws, self._ws = self._ws, None
        self._socket_path = None
        self._transport = ""
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass
