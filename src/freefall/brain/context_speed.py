"""P4 context & vision speed optimizations (deterministic Mode A1).

- Adaptive ROI / resolution / JPEG frame sizing with coordinate-exact Mapping
  and ElementTable alignment (snaps back to full resolution on turn 1, stalls,
  or escalation so accuracy never degrades).
- Sliding-window AX-tree diff compression + bounded confirmed-command history
  so 50+ step runs keep context tokens O(1) instead of growing linearly.
"""

from __future__ import annotations

import io
import math
from dataclasses import replace
from typing import Any

from ..elements import ElementTable
from ..types import DisplayGeometry, Frame

try:
    from PIL import Image
except Exception:  # pragma: no cover - Pillow is a runtime dep
    Image = None  # type: ignore[assignment]

PATCH_PX = 28  # Qwen2.5-VL / Qwen3-VL / Qwen3.8-VL spatial patch stride
ROI_PAD_PX = 160
ROI_MIN_W = 512
ROI_MIN_H = 320
ROI_MAX_AREA_RATIO = 0.55


def vision_tokens_estimate(width: int, height: int) -> int:
    """Estimate Qwen-VL patch tokens for an image of `width x height` pixels."""
    if width <= 0 or height <= 0:
        return 0
    return max(1, math.ceil(width / PATCH_PX) * math.ceil(height / PATCH_PX))


def estimate_text_tokens(text: str) -> int:
    """Fast deterministic token estimate (~4 chars/token) for telemetry & tests."""
    return max(1, (len(text) + 3) // 4) if text else 0


def _scale_table(table: ElementTable, new_w: int, new_h: int) -> ElementTable:
    """Scale every element rect linearly into `(new_w, new_h)` frame space."""
    if table.width <= 0 or table.height <= 0 or (table.width == new_w and table.height == new_h):
        return table
    sx = new_w / table.width
    sy = new_h / table.height
    scaled: dict[int, dict[str, Any]] = {}
    for n, el in table.elements.items():
        copy = dict(el)
        copy["x"] = int(round(el["x"] * sx))
        copy["y"] = int(round(el["y"] * sy))
        copy["w"] = max(1, int(round(el["w"] * sx)))
        copy["h"] = max(1, int(round(el["h"] * sy)))
        scaled[n] = copy
    return replace(table, width=new_w, height=new_h, elements=scaled)


def _compute_roi_box(frame: Frame) -> tuple[int, int, int, int] | None:
    """Return clamped padded `(x0, y0, x1, y1)` for a localized `changed_rect`, or None."""
    rect = frame.meta.get("changed_rect")
    if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in rect):
        return None
    rx, ry, rw, rh = (float(v) for v in rect)
    if rw <= 0 or rh <= 0 or frame.width <= 0 or frame.height <= 0:
        return None

    x0 = max(0, int(math.floor(rx - ROI_PAD_PX)))
    y0 = max(0, int(math.floor(ry - ROI_PAD_PX)))
    x1 = min(frame.width, int(math.ceil(rx + rw + ROI_PAD_PX)))
    y1 = min(frame.height, int(math.ceil(ry + rh + ROI_PAD_PX)))

    # Enforce minimum context window centered on the changed area.
    if x1 - x0 < ROI_MIN_W and frame.width >= ROI_MIN_W:
        cx = (x0 + x1) // 2
        x0 = max(0, min(frame.width - ROI_MIN_W, cx - ROI_MIN_W // 2))
        x1 = x0 + ROI_MIN_W
    if y1 - y0 < ROI_MIN_H and frame.height >= ROI_MIN_H:
        cy = (y0 + y1) // 2
        y0 = max(0, min(frame.height - ROI_MIN_H, cy - ROI_MIN_H // 2))
        y1 = y0 + ROI_MIN_H

    cw, ch = x1 - x0, y1 - y0
    if cw <= 0 or ch <= 0:
        return None
    if (cw * ch) / float(frame.width * frame.height) > ROI_MAX_AREA_RATIO:
        return None
    return x0, y0, x1, y1


def adapt_frame_and_table(
    frame: Frame,
    table: ElementTable | None,
    *,
    turn: int,
    repeat_streak: int = 0,
    escalated: bool = False,
    target_edge_steady: int = 1024,
    target_edge_deep: int = 896,
    roi_enabled: bool = True,
) -> tuple[Frame, ElementTable | None, dict[str, Any]]:
    """Adapt frame resolution / ROI crop + JPEG quality for multi-step turns.

    Keeps full resolution on turn 1, stalls, or after escalation. Preserves
    exact global screen coordinate mapping (`Mapping.for_frame`) and keeps
    `ElementTable` rects aligned for safety-gate hit-testing.
    """
    orig_vtok = vision_tokens_estimate(frame.width, frame.height)
    base_stats: dict[str, Any] = {
        "mode": "full",
        "orig_wh": (frame.width, frame.height),
        "out_wh": (frame.width, frame.height),
        "orig_vision_tok": orig_vtok,
        "out_vision_tok": orig_vtok,
        "orig_jpeg_bytes": len(frame.jpeg),
        "out_jpeg_bytes": len(frame.jpeg),
    }
    if Image is None or turn <= 1 or repeat_streak > 0 or escalated or len(frame.jpeg) < 64:
        return frame, table, base_stats

    try:
        img = Image.open(io.BytesIO(frame.jpeg))
        img.load()
    except Exception:
        return frame, table, base_stats

    if img.size != (frame.width, frame.height):
        # Never transform a mismatched synthetic/placeholder frame.
        return frame, table, base_stats

    # 1. Localized ROI crop when no AX table binds full-screen rects.
    if roi_enabled and table is None:
        box = _compute_roi_box(frame)
        if box is not None:
            x0, y0, x1, y1 = box
            crop = img.crop((x0, y0, x1, y1))
            if crop.mode != "RGB":
                crop = crop.convert("RGB")
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=64, optimize=True)
            out_bytes = buf.getvalue()
            cw, ch = crop.size
            d = frame.display or DisplayGeometry(0, 0.0, 0.0, float(frame.width), float(frame.height), 1.0)
            roi_display = DisplayGeometry(
                display_id=d.display_id,
                x=d.x + (x0 / frame.width) * d.width_pt,
                y=d.y + (y0 / frame.height) * d.height_pt,
                width_pt=(cw / frame.width) * d.width_pt,
                height_pt=(ch / frame.height) * d.height_pt,
                scale=d.scale,
                is_main=d.is_main,
            )
            roi_meta = dict(frame.meta)
            roi_meta["roi_box"] = [x0, y0, x1, y1]
            roi_frame = Frame(
                jpeg=out_bytes,
                width=cw,
                height=ch,
                t=frame.t,
                seq=frame.seq,
                display=roi_display,
                changed=frame.changed,
                diff=frame.diff,
                label=frame.label or f"ROI ({x0},{y0})-({x1},{y1})",
                meta=roi_meta,
            )
            base_stats.update(
                mode="roi",
                out_wh=(cw, ch),
                out_vision_tok=vision_tokens_estimate(cw, ch),
                out_jpeg_bytes=len(out_bytes),
            )
            return roi_frame, None, base_stats

    # 2. Adaptive resolution ladder for sustained multi-step or AX-guided turns.
    if table is not None or turn >= 6:
        target_edge = target_edge_deep
        quality = 58
        mode = f"scaled_{target_edge_deep}"
    else:
        target_edge = target_edge_steady
        quality = 62
        mode = f"scaled_{target_edge_steady}"

    long_edge = max(frame.width, frame.height)
    if long_edge <= target_edge:
        return frame, table, base_stats

    scale = target_edge / float(long_edge)
    new_w = max(28, int(round(frame.width * scale)))
    new_h = max(28, int(round(frame.height * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    if resized.mode != "RGB":
        resized = resized.convert("RGB")
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=quality, optimize=True)
    out_bytes = buf.getvalue()

    new_frame = Frame(
        jpeg=out_bytes,
        width=new_w,
        height=new_h,
        t=frame.t,
        seq=frame.seq,
        display=frame.display,
        changed=frame.changed,
        diff=frame.diff,
        label=frame.label,
        meta=dict(frame.meta),
    )
    new_table = _scale_table(table, new_w, new_h) if table is not None else None
    base_stats.update(
        mode=mode,
        out_wh=(new_w, new_h),
        out_vision_tok=vision_tokens_estimate(new_w, new_h),
        out_jpeg_bytes=len(out_bytes),
    )
    return new_frame, new_table, base_stats


class SlidingContextCompressor:
    """Sliding-window AX-tree diff compressor and bounded action-history window."""

    def __init__(self, *, keyframe_interval: int = 8, history_window: int = 6, min_overlap: float = 0.50):
        self.keyframe_interval = max(2, keyframe_interval)
        self.history_window = max(2, history_window)
        self.min_overlap = min_overlap
        self._prev_lines: dict[int, str] | None = None
        self._prev_turn: int = 0
        self._last_keyframe_turn: int = 0

    def reset(self) -> None:
        self._prev_lines = None
        self._prev_turn = 0
        self._last_keyframe_turn = 0

    def compress_elements(
        self,
        table: ElementTable | None,
        space: str,
        *,
        turn: int,
        force_full: bool = False,
    ) -> tuple[list[str] | None, dict[str, Any]]:
        """Return full AX lines on keyframes/app switches, else a compact diff vs prior turn."""
        if table is None:
            return None, {"ax_compressed": False, "orig_lines": 0, "out_lines": 0}
        raw_lines = table.lines(space)
        cur_map: dict[int, str] = {}
        for line in raw_lines:
            if line.startswith("#"):
                tok = line[1:].split(" ", 1)[0]
                if tok.isdigit():
                    cur_map[int(tok)] = line

        orig_chars = sum(len(l) for l in raw_lines)
        if (
            force_full
            or self._prev_lines is None
            or not cur_map
            or (turn - self._last_keyframe_turn) >= self.keyframe_interval
        ):
            self._prev_lines = cur_map
            self._prev_turn = turn
            self._last_keyframe_turn = turn
            return raw_lines, {
                "ax_compressed": False,
                "orig_lines": len(raw_lines),
                "out_lines": len(raw_lines),
                "orig_chars": orig_chars,
                "out_chars": orig_chars,
            }

        prev = self._prev_lines
        unchanged = sum(1 for k, v in cur_map.items() if prev.get(k) == v)
        overlap = unchanged / float(max(1, len(cur_map)))
        if overlap < self.min_overlap:
            self._prev_lines = cur_map
            self._prev_turn = turn
            self._last_keyframe_turn = turn
            return raw_lines, {
                "ax_compressed": False,
                "orig_lines": len(raw_lines),
                "out_lines": len(raw_lines),
                "orig_chars": orig_chars,
                "out_chars": orig_chars,
            }

        added_or_changed = [v for k, v in cur_map.items() if prev.get(k) != v]
        removed_ids = [f"#{k}" for k in prev if k not in cur_map]
        diff_lines = [
            f"[AX diff vs turn {self._prev_turn}: {unchanged} unchanged ids still valid; "
            f"{len(added_or_changed)} added/changed, {len(removed_ids)} removed]"
        ]
        diff_lines.extend(f"+ {line}" for line in added_or_changed)
        if removed_ids:
            diff_lines.append("Removed ids: " + ", ".join(removed_ids[:30]))

        self._prev_lines = cur_map
        self._prev_turn = turn
        out_chars = sum(len(l) for l in diff_lines)
        return diff_lines, {
            "ax_compressed": True,
            "orig_lines": len(raw_lines),
            "out_lines": len(diff_lines),
            "orig_chars": orig_chars,
            "out_chars": out_chars,
        }

    def compress_confirmed(self, confirmed: list[str]) -> list[str]:
        """Keep the latest sliding window verbatim and fold older steps into 1 line."""
        if len(confirmed) <= self.history_window:
            return confirmed
        omitted = len(confirmed) - self.history_window
        return [f"[{omitted} earlier steps completed]", *confirmed[-self.history_window :]]
