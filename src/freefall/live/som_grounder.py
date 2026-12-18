"""Set-of-Mark (SoM) Visual Tagging Hybrid Grounder (Tier 1.8).

Targets UI inside `<canvas>`, WebGL, image buttons, or non-AX/non-DOM surfaces:
1. Deterministically generates numbered candidate boxes from:
   - AX leaf rects (unlabeled/graphic/interactive leaves in frame bounds),
   - Fast edge/contour proposals (downscaled grayscale gradient + connected components),
   - Adaptive grid ROI proposals covering sparse canvas/WebGL regions.
2. Renders a crisp, high-contrast numbered JPEG overlay (`[1]`, `[2]`, ...) in <15 ms.
3. Queries a single-forward-pass tag picker cascade (`gemini-decision-2`,
   `clef-full:18121`, `rig-vision:8301`, `blackwell:8111`) to choose ONE tag ID.
4. Maps the chosen tag ID back to the exact original frame `SomBox` with zero
   coordinate drift regardless of overlay JPEG scaling.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence

import httpx
from PIL import Image, ImageDraw, ImageFilter

from ..types import Frame

try:  # Fast C-level gradient & connected components when NumPy is installed.
    import numpy as _np
except Exception:  # pragma: no cover - Pillow fallback
    _np = None

DEFAULT_FLEET_PICKERS: dict[str, dict[str, str]] = {
    "clef-full:18121": {
        "base_url": "http://rig-256gb-mac-studio.tail4d96b3.ts.net:18121/v1",
        "model": "clef-full",
        "env": "FREEFALL_CLEF_BASE_URL",
    },
    "rig-vision:8301": {
        "base_url": "http://rig-256gb-mac-studio.tail4d96b3.ts.net:8301/v1",
        "model": "rig-vision",
        "env": "FREEFALL_RIG_VISION_BASE_URL",
    },
    "blackwell:8111": {
        "base_url": "http://100.67.126.117:8111/v1",
        "model": "looped-qwen38-flash-next-t3",
        "env": "FREEFALL_BLACKWELL_BASE_URL",
    },
}

DEFAULT_PICKER_ORDER: tuple[str, ...] = (
    "gemini-decision-2",
    "clef-full:18121",
    "rig-vision:8301",
    "blackwell:8111",
)

# High-contrast color palette cycled across boxes for visual separation.
_TAG_COLORS: tuple[tuple[int, int, int], ...] = (
    (220, 38, 38),   # red
    (37, 99, 235),   # blue
    (5, 150, 105),   # emerald
    (217, 119, 6),   # amber
    (147, 51, 234),  # purple
    (8, 145, 178),   # cyan
)

_SOURCE_PRIORITY: dict[str, int] = {
    "ax_leaf": 3,
    "edge_contour": 2,
    "grid_roi": 1,
}

_TAG_INT_RE = re.compile(r"\b(\d{1,3})\b")


@dataclass(frozen=True, slots=True)
class SomBox:
    """One Set-of-Mark candidate box in exact original frame pixel coordinates."""

    tag: int
    x: int
    y: int
    w: int
    h: int
    source: str  # "ax_leaf" | "edge_contour" | "grid_roi"
    label: str = ""
    role: str = ""
    confidence: float = 1.0

    @property
    def cx(self) -> int:
        return int(round(self.x + self.w / 2.0))

    @property
    def cy(self) -> int:
        return int(round(self.y + self.h / 2.0))

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def as_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "cx": self.cx,
            "cy": self.cy,
            "source": self.source,
            "label": self.label,
            "role": self.role,
        }


@dataclass(frozen=True)
class SomOverlay:
    """Rendered numbered JPEG overlay paired with exact zero-drift original boxes."""

    jpeg: bytes
    width: int  # original frame width
    height: int  # original frame height
    render_width: int  # rendered JPEG width (may be downscaled)
    render_height: int  # rendered JPEG height
    boxes: tuple[SomBox, ...]
    by_tag: dict[int, SomBox]
    render_ms: float = 0.0

    def map_tag(self, tag: int) -> SomBox | None:
        return self.by_tag.get(int(tag))


@dataclass(frozen=True, slots=True)
class SomResult:
    """Resolved Set-of-Mark pick mapped cleanly to original frame coordinates."""

    tag: int
    box: SomBox
    x: int
    y: int
    picker: str
    confidence: float
    ms: float
    candidate_count: int
    render_ms: float


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = max(0, aw * ah) + max(0, bw * bh) - inter
    return inter / union if union > 0 else 0.0


def _clamp_box(x: int, y: int, w: int, h: int, fw: int, fh: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(fw, int(x)))
    y1 = max(0, min(fh, int(y)))
    x2 = max(0, min(fw, int(x + w)))
    y2 = max(0, min(fh, int(y + h)))
    cw, ch = x2 - x1, y2 - y1
    if cw <= 0 or ch <= 0:
        return None
    return (x1, y1, cw, ch)


def _propose_ax_leaves(
    ax_elements: Sequence[dict[str, Any]] | None,
    fw: int,
    fh: int,
    *,
    min_dim: int = 12,
    max_area_ratio: float = 0.45,
) -> list[dict[str, Any]]:
    if not ax_elements:
        return []
    frame_area = max(1, fw * fh)
    out: list[dict[str, Any]] = []
    for el in ax_elements:
        if not isinstance(el, dict):
            continue
        try:
            raw_x = int(round(float(el.get("x", 0))))
            raw_y = int(round(float(el.get("y", 0))))
            raw_w = int(round(float(el.get("w", 0))))
            raw_h = int(round(float(el.get("h", 0))))
        except (TypeError, ValueError):
            continue
        clamped = _clamp_box(raw_x, raw_y, raw_w, raw_h, fw, fh)
        if clamped is None:
            continue
        x, y, w, h = clamped
        if w < min_dim or h < min_dim:
            continue
        if (w * h) / frame_area > max_area_ratio:
            continue
        label = next((str(el[k]).strip() for k in ("title", "label", "placeholder", "id") if el.get(k)), "")
        out.append(
            {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "source": "ax_leaf",
                "label": label[:80],
                "role": str(el.get("role") or ""),
                "confidence": 1.0,
            }
        )
    return out


def _propose_edge_contours(
    img: Image.Image,
    fw: int,
    fh: int,
    *,
    work_w: int = 240,
    min_dim: int = 14,
    max_area_ratio: float = 0.40,
    max_proposals: int = 24,
) -> list[dict[str, Any]]:
    """Fast deterministic edge/contour region proposals for canvas/WebGL/image UI."""
    if fw <= 0 or fh <= 0:
        return []
    scale = min(1.0, work_w / max(1, fw))
    sw = max(16, int(round(fw * scale)))
    sh = max(16, int(round(fh * scale)))
    gray = img.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)
    edges = gray.filter(ImageFilter.FIND_EDGES)

    # Build a downscaled binary edge mask (zero border to suppress frame-edge artifacts).
    if _np is not None:
        arr = _np.asarray(edges, dtype=_np.uint8).copy()
        arr[0, :] = 0
        arr[-1, :] = 0
        arr[:, 0] = 0
        arr[:, -1] = 0
        nz = arr[arr > 12]
        if nz.size == 0:
            return []
        thresh = min(40, max(20, int(_np.percentile(nz, 50))))
        mask = arr >= thresh
        # 1-pixel dilation connects broken button borders deterministically.
        dil = mask.copy()
        dil[1:, :] |= mask[:-1, :]
        dil[:-1, :] |= mask[1:, :]
        dil[:, 1:] |= mask[:, :-1]
        dil[:, :-1] |= mask[:, 1:]
        grid = dil.tolist()
    else:  # pragma: no cover - Pillow-only fallback
        raw = list(edges.getdata())
        thresh = 36
        grid = [[False] * sw for _ in range(sh)]
        for r in range(1, sh - 1):
            row_off = r * sw
            for c in range(1, sw - 1):
                if raw[row_off + c] >= thresh:
                    grid[r][c] = True

    visited = [[False] * sw for _ in range(sh)]
    sx = fw / sw
    sy = fh / sh
    frame_area = max(1, fw * fh)
    boxes: list[tuple[int, int, int, int, int]] = []  # (area, x, y, w, h)

    for r in range(1, sh - 1):
        row = grid[r]
        vrow = visited[r]
        for c in range(1, sw - 1):
            if not row[c] or vrow[c]:
                continue
            q = deque([(r, c)])
            vrow[c] = True
            min_r = max_r = r
            min_c = max_c = c
            pixels = 0
            while q:
                cr, cc = q.popleft()
                pixels += 1
                if cr < min_r:
                    min_r = cr
                if cr > max_r:
                    max_r = cr
                if cc < min_c:
                    min_c = cc
                if cc > max_c:
                    max_c = cc
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < sh and 0 <= nc < sw and grid[nr][nc] and not visited[nr][nc]:
                        visited[nr][nc] = True
                        q.append((nr, nc))
            if pixels < 6:
                continue
            bx = int(round(min_c * sx))
            by = int(round(min_r * sy))
            bw = int(round((max_c - min_c + 1) * sx))
            bh = int(round((max_r - min_r + 1) * sy))
            clamped = _clamp_box(bx, by, bw, bh, fw, fh)
            if clamped is None:
                continue
            x, y, w, h = clamped
            if w < min_dim or h < min_dim:
                continue
            if (w * h) / frame_area > max_area_ratio:
                continue
            boxes.append((pixels, x, y, w, h))

    # Keep strongest contour proposals deterministically (highest pixel energy, then top-left).
    boxes.sort(key=lambda item: (-item[0], item[2], item[1]))
    return [
        {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "source": "edge_contour",
            "label": "",
            "role": "graphic",
            "confidence": 0.9,
        }
        for _, x, y, w, h in boxes[:max_proposals]
    ]


def _propose_grid_rois(
    existing: Sequence[dict[str, Any]],
    fw: int,
    fh: int,
    *,
    cols: int = 4,
    rows: int = 3,
    cover_iou_skip: float = 0.25,
) -> list[dict[str, Any]]:
    """Adaptive coarse grid ROIs covering sparse canvas/WebGL zones without overlapping existing boxes."""
    if fw <= 0 or fh <= 0 or cols <= 0 or rows <= 0:
        return []
    cell_w = fw / cols
    cell_h = fh / rows
    existing_rects = [(e["x"], e["y"], e["w"], e["h"]) for e in existing]
    out: list[dict[str, Any]] = []
    for r in range(rows):
        for c in range(cols):
            x = int(round(c * cell_w))
            y = int(round(r * cell_h))
            w = int(round((c + 1) * cell_w)) - x
            h = int(round((r + 1) * cell_h)) - y
            if w < 24 or h < 24:
                continue
            rect = (x, y, w, h)
            # Skip grid cell if an AX leaf or edge contour already covers its center or substantial area.
            cx, cy = x + w / 2.0, y + h / 2.0
            covered = False
            for er in existing_rects:
                ex, ey, ew, eh = er
                if (ex <= cx <= ex + ew and ey <= cy <= ey + eh) or box_iou(rect, er) >= cover_iou_skip:
                    covered = True
                    break
            if covered:
                continue
            out.append(
                {
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "source": "grid_roi",
                    "label": f"region r{r + 1}c{c + 1}",
                    "role": "region",
                    "confidence": 0.75,
                }
            )
    return out


def build_som_candidates(
    frame: Frame,
    *,
    ax_elements: Sequence[dict[str, Any]] | None = None,
    max_boxes: int = 36,
    grid_cols: int = 4,
    grid_rows: int = 3,
    include_grid: bool = True,
    iou_dedup: float = 0.55,
) -> list[SomBox]:
    """Deterministically build numbered Set-of-Mark candidate boxes in exact original frame coords."""
    img = Image.open(io.BytesIO(frame.jpeg))
    fw = frame.width or img.width
    fh = frame.height or img.height

    ax_props = _propose_ax_leaves(ax_elements, fw, fh)
    edge_props = _propose_edge_contours(img, fw, fh)
    base = ax_props + edge_props
    grid_props = _propose_grid_rois(base, fw, fh, cols=grid_cols, rows=grid_rows) if include_grid else []

    # Priority order for NMS deduplication: ax_leaf > edge_contour > grid_roi.
    merged: list[dict[str, Any]] = []
    for cand in sorted(
        base + grid_props,
        key=lambda c: (-_SOURCE_PRIORITY.get(c["source"], 0), round(c["y"] / 16), c["x"], -(c["w"] * c["h"])),
    ):
        rect = (cand["x"], cand["y"], cand["w"], cand["h"])
        cx = cand["x"] + cand["w"] / 2.0
        cy = cand["y"] + cand["h"] / 2.0
        dup = False
        for kept in merged:
            krect = (kept["x"], kept["y"], kept["w"], kept["h"])
            if box_iou(rect, krect) >= iou_dedup:
                dup = True
                break
            kcx = kept["x"] + kept["w"] / 2.0
            kcy = kept["y"] + kept["h"] / 2.0
            if abs(cx - kcx) <= 10 and abs(cy - kcy) <= 10 and abs(cand["w"] - kept["w"]) <= 18 and abs(cand["h"] - kept["h"]) <= 18:
                dup = True
                break
        if not dup:
            merged.append(cand)
        if len(merged) >= max_boxes:
            break

    # Deterministic reading order (top-to-bottom bands, left-to-right) for numbered tag assignment.
    merged.sort(key=lambda c: (round(c["y"] / 16), c["x"], c["y"], -(c["w"] * c["h"])))
    return [
        SomBox(
            tag=idx,
            x=int(c["x"]),
            y=int(c["y"]),
            w=int(c["w"]),
            h=int(c["h"]),
            source=str(c["source"]),
            label=str(c.get("label") or ""),
            role=str(c.get("role") or ""),
            confidence=float(c.get("confidence", 1.0)),
        )
        for idx, c in enumerate(merged, start=1)
    ]


def render_som_overlay(
    frame: Frame,
    boxes: Sequence[SomBox],
    *,
    max_edge: int = 1280,
    jpeg_quality: int = 75,
) -> SomOverlay:
    """Render visible numbered tags onto a fast JPEG overlay while preserving exact original boxes."""
    t0 = time.perf_counter()
    img = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
    orig_w = frame.width or img.width
    orig_h = frame.height or img.height

    scale = min(1.0, max_edge / max(1, img.width, img.height))
    if scale < 1.0:
        rw = max(1, int(round(img.width * scale)))
        rh = max(1, int(round(img.height * scale)))
        canvas = img.resize((rw, rh), Image.Resampling.BILINEAR)
    else:
        rw, rh = img.width, img.height
        canvas = img.copy()

    sx = rw / max(1, orig_w)
    sy = rh / max(1, orig_h)
    draw = ImageDraw.Draw(canvas)

    for box in boxes:
        color = _TAG_COLORS[(box.tag - 1) % len(_TAG_COLORS)]
        x1 = max(0, min(rw - 1, int(round(box.x * sx))))
        y1 = max(0, min(rh - 1, int(round(box.y * sy))))
        x2 = max(x1 + 1, min(rw - 1, int(round((box.x + box.w) * sx))))
        y2 = max(y1 + 1, min(rh - 1, int(round((box.y + box.h) * sy))))

        # Bounding outline
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)

        # Solid high-contrast tag pill anchored at top-left of box
        tag_text = str(box.tag)
        pill_w = max(16, 8 * len(tag_text) + 6)
        pill_h = 14
        px1 = x1
        py1 = max(0, y1 - pill_h) if y1 >= pill_h else y1
        px2 = min(rw - 1, px1 + pill_w)
        py2 = min(rh - 1, py1 + pill_h)
        draw.rectangle((px1, py1, px2, py2), fill=color)
        draw.text((px1 + 3, py1 + 2), tag_text, fill=(255, 255, 255))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=jpeg_quality, optimize=False)
    jpeg = buf.getvalue()
    boxes_tuple = tuple(boxes)
    return SomOverlay(
        jpeg=jpeg,
        width=orig_w,
        height=orig_h,
        render_width=rw,
        render_height=rh,
        boxes=boxes_tuple,
        by_tag={b.tag: b for b in boxes_tuple},
        render_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def map_tag_to_box(overlay: SomOverlay, tag: int | None) -> SomBox | None:
    """Zero-drift mapping from a picker's selected tag ID back to exact original frame coordinates."""
    if tag is None:
        return None
    return overlay.by_tag.get(int(tag))


def parse_som_tag(raw: str | int | None, valid_tags: set[int]) -> int | None:
    """Strictly parse a single tag integer (`7`, `[7]`, `{"tag": 7}`) or return None on none/invalid."""
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw if raw in valid_tags else None
    text = str(raw).strip()
    if not text:
        return None
    low = text.lower()
    if low in ("none", "null", "0", "n/a", "none of these"):
        return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "tag" in obj:
                return parse_som_tag(obj["tag"], valid_tags)
        except Exception:
            pass
    m = _TAG_INT_RE.search(text)
    if not m:
        return None
    val = int(m.group(1))
    return val if val in valid_tags else None


def _som_legend(boxes: Sequence[SomBox]) -> str:
    lines: list[str] = []
    for b in boxes:
        desc = f"{b.role} '{b.label}'".strip() if b.label else b.source
        lines.append(f"[{b.tag}] {desc} ({b.w}x{b.h})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Single-forward-pass Tag Pickers (gemini-decision-2 / clef-full / rig-vision / blackwell)
# ---------------------------------------------------------------------------


PickerFn = Callable[[str, SomOverlay], Awaitable[tuple[int | None, float]]]


async def pick_with_decider(
    decider: Any,
    target: str,
    overlay: SomOverlay,
    *,
    timeout_s: float = 4.0,
) -> tuple[int | None, float]:
    """Single-forward-pass 0-output-token tag pick through `gemini-decision-2` / Decider."""
    from ..decide.base import Question

    if not overlay.boxes:
        return None, 0.0
    options = [str(b.tag) for b in overlay.boxes] + ["none"]
    q = Question(
        name="som_tag",
        kind="choice",
        instructions=(
            "The attached screenshot has numbered Set-of-Mark boxes [1..N]. "
            f"Which single numbered box contains the target: {target!r}? "
            "Reply with the tag number only, or 'none' if absent."
        ),
        options=options,
    )
    state = {"som": True, "legend": _som_legend(overlay.boxes), "tag_count": len(overlay.boxes)}
    som_frame = Frame(
        jpeg=overlay.jpeg,
        width=overlay.render_width,
        height=overlay.render_height,
        seq=0,
        t=0.0,
    )
    async with asyncio.timeout(timeout_s):
        answers = await decider.decide([q], images=[som_frame], state=state)
    a = answers[0] if answers else None
    if a is None or not a.choice:
        return None, 0.0
    tag = parse_som_tag(a.choice, set(overlay.by_tag))
    if tag is None:
        return None, 0.0
    conf = (a.probabilities or {}).get(a.choice, a.confidence if a.confidence is not None else 0.85)
    conf_f = float(conf) if conf is not None else 0.85
    if conf_f < 0.35:
        return None, conf_f
    return tag, conf_f


async def pick_with_openai_vision(
    base_url: str,
    model: str,
    target: str,
    overlay: SomOverlay,
    *,
    api_key: str | None = None,
    timeout_s: float = 4.5,
    client: httpx.AsyncClient | None = None,
) -> tuple[int | None, float]:
    """Single-forward-pass vision tag picker against clef-full:18121 / rig-vision:8301 / blackwell:8111."""
    if not overlay.boxes:
        return None, 0.0
    b64 = base64.b64encode(overlay.jpeg).decode("ascii")
    prompt = (
        f"Target: {target}\n"
        "Look at the numbered Set-of-Mark boxes in the image. "
        "Reply with ONLY the single integer tag number (e.g. 4) or 'none'.\n"
        f"Boxes:\n{_som_legend(overlay.boxes)}"
    )
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 8,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = base_url.rstrip("/") + "/chat/completions"

    async def _post(http: httpx.AsyncClient) -> dict[str, Any]:
        async with asyncio.timeout(timeout_s):
            r = await http.post(url, json=payload, headers=headers)
            r.raise_for_status()
            return r.json()

    if client is not None:
        data = await _post(client)
    else:
        async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as http:
            data = await _post(http)

    content = ""
    choices = data.get("choices") or []
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
    tag = parse_som_tag(content, set(overlay.by_tag))
    if tag is None:
        return None, 0.0
    return tag, 0.85


class SomGrounder:
    """Tier 1.8 Set-of-Mark hybrid grounder with multi-picker failover and zero coordinate drift."""

    def __init__(
        self,
        *,
        decider: Any = None,
        picker_order: Sequence[str] = DEFAULT_PICKER_ORDER,
        endpoints: dict[str, dict[str, str]] | None = None,
        custom_pickers: dict[str, PickerFn] | None = None,
        max_boxes: int = 36,
        max_edge: int = 1280,
        jpeg_quality: int = 75,
        timeout_s: float = 4.0,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.decider = decider
        self.picker_order = tuple(picker_order)
        self.endpoints = {k: dict(v) for k, v in (endpoints or DEFAULT_FLEET_PICKERS).items()}
        self.custom_pickers = dict(custom_pickers or {})
        self.max_boxes = int(max_boxes)
        self.max_edge = int(max_edge)
        self.jpeg_quality = int(jpeg_quality)
        self.timeout_s = float(timeout_s)
        self.http_client = http_client
        self.stats: dict[str, int] = {"calls": 0, "hits": 0, "misses": 0, "picker_errors": 0}

    def build_overlay(
        self,
        frame: Frame,
        *,
        ax_elements: Sequence[dict[str, Any]] | None = None,
    ) -> SomOverlay:
        boxes = build_som_candidates(frame, ax_elements=ax_elements, max_boxes=self.max_boxes)
        return render_som_overlay(frame, boxes, max_edge=self.max_edge, jpeg_quality=self.jpeg_quality)

    async def _run_picker(self, name: str, target: str, overlay: SomOverlay) -> tuple[int | None, float]:
        if name in self.custom_pickers:
            return await self.custom_pickers[name](target, overlay)
        if name in ("gemini-decision-2", "gemini-decision", "decider"):
            if self.decider is None:
                return None, 0.0
            return await pick_with_decider(self.decider, target, overlay, timeout_s=self.timeout_s)
        spec = self.endpoints.get(name)
        if spec is None:
            return None, 0.0
        env_key = spec.get("env", "")
        base_url = (os.environ.get(env_key) if env_key else None) or spec.get("base_url", "")
        if not base_url:
            return None, 0.0
        model = spec.get("model", name)
        return await pick_with_openai_vision(
            base_url,
            model,
            target,
            overlay,
            timeout_s=self.timeout_s,
            client=self.http_client,
        )

    async def locate(
        self,
        target: str,
        frame: Frame,
        *,
        ax_elements: Sequence[dict[str, Any]] | None = None,
    ) -> SomResult | None:
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        overlay = self.build_overlay(frame, ax_elements=ax_elements)
        if not overlay.boxes:
            self.stats["misses"] += 1
            return None

        for picker_name in self.picker_order:
            try:
                tag, conf = await self._run_picker(picker_name, target, overlay)
            except Exception:
                self.stats["picker_errors"] += 1
                continue
            box = map_tag_to_box(overlay, tag)
            if box is not None:
                self.stats["hits"] += 1
                return SomResult(
                    tag=box.tag,
                    box=box,
                    x=box.cx,
                    y=box.cy,
                    picker=picker_name,
                    confidence=conf,
                    ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    candidate_count=len(overlay.boxes),
                    render_ms=overlay.render_ms,
                )

        self.stats["misses"] += 1
        return None
