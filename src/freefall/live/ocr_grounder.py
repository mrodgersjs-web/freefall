"""Local Apple Vision OCR / Text-Box Grounder (Tier 1.5).

Finds exact visible text bounding boxes locally on Apple Silicon Neural Engine
in ~6-25 ms with ZERO LLM/network cost when an element is absent from CDP DOM
and macOS Accessibility (Electron canvases, PDFs, images, remote desktops, games).

When multiple OCR text boxes match a spoken target, fuses them with JEV indexed
choice using visible text, OCR confidence, spatial proximity, and stable IDs.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import math
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..types import Frame

_WORD_RE = re.compile(r"[a-z0-9]+")
_ROLE_NOISE = {
    "the",
    "a",
    "an",
    "button",
    "link",
    "tab",
    "item",
    "option",
    "label",
    "text",
    "click",
    "press",
    "tap",
    "open",
    "select",
    "on",
    "in",
    "of",
    "to",
    "at",
    "for",
}
_ORDINALS: dict[str, int] = {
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
    "last": -1,
}


def stable_ocr_id(text: str, x: int, y: int, w: int, h: int) -> str:
    """Deterministic element ID stable across minor 8px layout jitter."""
    norm = " ".join(_WORD_RE.findall((text or "").lower()))
    qx, qy = int(round(x / 8.0)), int(round(y / 8.0))
    qw, qh = int(round(w / 8.0)), int(round(h / 8.0))
    digest = hashlib.sha1(f"{norm}|{qx},{qy},{qw},{qh}".encode("utf-8")).hexdigest()[:8]
    return f"ocr:{digest}"


@dataclass(frozen=True, slots=True)
class OcrBox:
    """One locally recognized text box in top-left pixel frame coordinates."""

    id: str
    text: str
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0

    @classmethod
    def make(cls, text: str, x: int, y: int, w: int, h: int, confidence: float = 1.0) -> OcrBox:
        clean = " ".join((text or "").split())
        ix, iy, iw, ih = int(x), int(y), max(1, int(w)), max(1, int(h))
        return cls(
            id=stable_ocr_id(clean, ix, iy, iw, ih),
            text=clean,
            x=ix,
            y=iy,
            w=iw,
            h=ih,
            confidence=round(max(0.0, min(1.0, float(confidence))), 3),
        )

    @property
    def cx(self) -> int:
        return int(round(self.x + self.w / 2.0))

    @property
    def cy(self) -> int:
        return int(round(self.y + self.h / 2.0))

    def as_candidate(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": "ocr_text",
            "title": self.text,
            "label": self.text,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "cx": self.cx,
            "cy": self.cy,
            "confidence": self.confidence,
            "source": "ocr_vision",
        }


@dataclass(frozen=True, slots=True)
class OcrResult:
    """Resolved Tier 1.5 OCR text-box hit."""

    box: OcrBox
    x: int
    y: int
    via: str  # "ocr_vision" | "ocr+jev"
    score: float
    ms: float
    matches_considered: int


@functools.lru_cache(maxsize=1)
def _load_apple_vision() -> tuple[Any, Any, Any] | None:
    """Load macOS Vision.framework in-process via PyObjC (zero subprocess overhead)."""
    if sys.platform != "darwin":
        return None
    try:
        import objc
        from Foundation import NSData

        ns: dict[str, Any] = {}
        objc.loadBundle(
            "Vision",
            ns,
            bundle_path="/System/Library/Frameworks/Vision.framework",
            scan_classes=True,
        )
        handler_cls = ns.get("VNImageRequestHandler")
        req_cls = ns.get("VNRecognizeTextRequest")
        if handler_cls is None or req_cls is None:
            return None
        return (NSData, handler_cls, req_cls)
    except Exception:
        return None


def vision_ocr_available() -> bool:
    """True when Apple Vision OCR is loadable in-process on this Mac."""
    return _load_apple_vision() is not None


class VisionOcrBridge:
    """In-process macOS Vision.framework text recognizer (~6-20ms on Apple Silicon)."""

    def __init__(self, *, accurate: bool = False, language_correction: bool = False):
        self.accurate = bool(accurate)
        self.language_correction = bool(language_correction)

    def extract(self, frame: Frame) -> list[OcrBox]:
        loaded = _load_apple_vision()
        if loaded is None or not frame.jpeg or frame.width <= 0 or frame.height <= 0:
            return []
        NSData, VNImageRequestHandler, VNRecognizeTextRequest = loaded
        data = NSData.dataWithBytes_length_(frame.jpeg, len(frame.jpeg))
        req = VNRecognizeTextRequest.alloc().init()
        # 0 = VNRequestTextRecognitionLevelAccurate, 1 = VNRequestTextRecognitionLevelFast (~6ms)
        req.setRecognitionLevel_(0 if self.accurate else 1)
        req.setUsesLanguageCorrection_(self.language_correction)
        handler = VNImageRequestHandler.alloc().initWithData_options_(data, {})
        res = handler.performRequests_error_([req], None)
        ok = res[0] if isinstance(res, tuple) else bool(res)
        if not ok:
            return []
        boxes: list[OcrBox] = []
        fw, fh = float(frame.width), float(frame.height)
        for obs in req.results() or ():
            top = obs.topCandidates_(1)
            if not top:
                continue
            cand = top[0]
            text = str(cand.string() or "").strip()
            if not text:
                continue
            conf = float(cand.confidence())
            bb = obs.boundingBox()
            # Vision normalized origin is bottom-left; convert cleanly to top-left pixels.
            x = max(0, int(round(bb.origin.x * fw)))
            y = max(0, int(round((1.0 - bb.origin.y - bb.size.height) * fh)))
            w = max(1, int(round(bb.size.width * fw)))
            h = max(1, int(round(bb.size.height * fh)))
            boxes.append(OcrBox.make(text, x, y, w, h, confidence=conf))
        # Deterministic reading order (top-to-bottom bands, left-to-right).
        boxes.sort(key=lambda b: (round(b.y / 12.0), b.x, b.id))
        return boxes


def _parse_query(target: str) -> tuple[str, list[str], int | None]:
    raw = " ".join((target or "").lower().split())
    tokens = _WORD_RE.findall(raw)
    ordinal: int | None = None
    filtered: list[str] = []
    for tok in tokens:
        if ordinal is None and tok in _ORDINALS:
            ordinal = _ORDINALS[tok]
            continue
        if tok in _ROLE_NOISE:
            continue
        filtered.append(tok)
    clean_phrase = " ".join(filtered) if filtered else raw
    return clean_phrase, filtered or tokens, ordinal


def score_ocr_match(
    target: str,
    box: OcrBox,
    *,
    hint_xy: tuple[int, int] | None = None,
    frame_diag: float = 1468.0,
) -> float:
    """Score one OCR text box against a target using text match, confidence, and spatial proximity."""
    phrase, q_tokens, _ = _parse_query(target)
    if not q_tokens:
        return 0.0
    box_norm = " ".join(_WORD_RE.findall(box.text.lower()))
    if not box_norm:
        return 0.0
    box_tokens = box_norm.split()
    box_set = set(box_tokens)

    if phrase == box_norm:
        text_score = 1.0
    elif phrase and phrase in box_norm:
        text_score = 0.88 if box_norm.startswith(phrase) else 0.82
    else:
        matched = 0.0
        for qt in q_tokens:
            if qt in box_set:
                matched += 1.0
            elif any(bt.startswith(qt) or qt.startswith(bt) for bt in box_tokens if len(bt) >= 3 and len(qt) >= 3):
                matched += 0.7
        coverage = matched / len(q_tokens)
        if coverage <= 0.0:
            return 0.0
        precision = matched / max(len(box_tokens), len(q_tokens))
        text_score = 0.72 * coverage + 0.18 * precision

    # Normalize Apple Vision Fast confidence (caps at 0.5) cleanly onto [0.75, 1.0].
    conf_factor = 0.75 + 0.25 * min(1.0, max(0.0, box.confidence) * 2.0 if box.confidence <= 0.5 else box.confidence)

    prox_bonus = 0.0
    if hint_xy is not None and frame_diag > 0:
        dist = math.hypot(box.cx - hint_xy[0], box.cy - hint_xy[1])
        prox_bonus = max(0.0, 0.08 * (1.0 - min(1.0, dist / frame_diag)))

    # Reserve 0.08 headroom when hint_xy is provided so spatial proximity breaks ties cleanly.
    base_weight = 0.92 if hint_xy is not None else 1.0
    return round(min(1.0, text_score * conf_factor * base_weight + prox_bonus), 4)


def format_ocr_jev_option(index: int, box: OcrBox, *, hint_xy: tuple[int, int] | None = None) -> str:
    """Compact JEV indexed choice line including text, confidence, proximity, and stable ID."""
    prox = ""
    if hint_xy is not None:
        dist = int(round(math.hypot(box.cx - hint_xy[0], box.cy - hint_xy[1])))
        prox = f" dist={dist}px"
    return f"[{index}] ocr_text '{box.text}' ({box.cx},{box.cy} conf={box.confidence:.2f}{prox} id={box.id})"


ExtractFn = Callable[[Frame], Sequence[OcrBox]]


class LocalOcrGrounder:
    """Tier 1.5 local OCR grounder with single-frame caching and JEV multi-match fusion."""

    def __init__(
        self,
        *,
        extract_fn: ExtractFn | None = None,
        chooser: Any = None,
        accurate: bool = False,
        min_score: float = 0.48,
        ambiguity_margin: float = 0.12,
        max_jev_choices: int = 16,
    ):
        self._bridge = VisionOcrBridge(accurate=accurate) if extract_fn is None else None
        self.extract_fn = extract_fn
        self.chooser = chooser
        self.min_score = float(min_score)
        self.ambiguity_margin = float(ambiguity_margin)
        self.max_jev_choices = int(max_jev_choices)
        self._cache_key: tuple[int, int, int, int] | None = None
        self._cache_boxes: list[OcrBox] = []
        self.stats: dict[str, int] = {
            "calls": 0,
            "cache_hits": 0,
            "direct_hits": 0,
            "jev_fused_hits": 0,
            "misses": 0,
        }

    def available(self) -> bool:
        return self.extract_fn is not None or vision_ocr_available()

    async def extract_boxes(self, frame: Frame) -> list[OcrBox]:
        key = (frame.seq, frame.width, frame.height, len(frame.jpeg))
        if self._cache_key == key and self._cache_boxes:
            self.stats["cache_hits"] += 1
            return list(self._cache_boxes)
        if self.extract_fn is not None:
            boxes = list(self.extract_fn(frame))
        elif self._bridge is not None:
            boxes = await asyncio.to_thread(self._bridge.extract, frame)
        else:
            boxes = []
        self._cache_key = key
        self._cache_boxes = boxes
        return list(boxes)

    async def _fuse_with_jev(
        self,
        target: str,
        candidates: list[tuple[OcrBox, float]],
        chooser: Any,
        *,
        hint_xy: tuple[int, int] | None = None,
    ) -> OcrBox | None:
        from ..decide.base import Question

        picked_boxes = [b for b, _ in candidates[: self.max_jev_choices]]
        # Sort in deterministic reading order for JEV indexed selection
        picked_boxes.sort(key=lambda b: (round(b.y / 12.0), b.x, b.id))
        options = [format_ocr_jev_option(i + 1, b, hint_xy=hint_xy) for i, b in enumerate(picked_boxes)]
        options.append("none of these")
        q = Question(
            name="ocr_target",
            kind="choice",
            instructions=(
                "Multiple local OCR text boxes matched on screen in reading order (top to bottom). "
                "Use visible text, confidence, spatial position/distance, and stable ID. "
                f"Which single element matches: {target!r}?"
            ),
            options=options,
        )
        state = {
            "indexed_action_space": True,
            "ocr_candidates": [b.as_candidate() for b in picked_boxes],
            "candidate_count": len(picked_boxes),
        }
        try:
            async with asyncio.timeout(4.0):
                answers = await chooser.decide([q], state=state)
        except Exception:
            return None
        a = answers[0] if answers else None
        if a is None or not a.choice or a.choice == "none of these":
            return None
        prob = (a.probabilities or {}).get(a.choice, a.confidence if a.confidence is not None else 1.0)
        if prob is not None and prob < 0.4:
            return None
        return picked_boxes[options.index(a.choice)] if a.choice in options else None

    async def locate(
        self,
        target: str,
        frame: Frame,
        *,
        chooser: Any = None,
        hint_xy: tuple[int, int] | None = None,
    ) -> OcrResult | None:
        t0 = time.perf_counter()
        self.stats["calls"] += 1
        if not target or not target.strip():
            self.stats["misses"] += 1
            return None
        boxes = await self.extract_boxes(frame)
        if not boxes:
            self.stats["misses"] += 1
            return None

        _, _, ordinal = _parse_query(target)
        diag = math.hypot(frame.width or 1280, frame.height or 720)
        scored: list[tuple[OcrBox, float]] = []
        for b in boxes:
            sc = score_ocr_match(target, b, hint_xy=hint_xy, frame_diag=diag)
            if sc >= self.min_score:
                scored.append((b, sc))

        if not scored:
            self.stats["misses"] += 1
            return None

        # Explicit ordinal ("second Submit", "last Save") selects directly in reading order with 0 LLM cost.
        if ordinal is not None:
            ordered = sorted(scored, key=lambda item: (round(item[0].y / 12.0), item[0].x, item[0].id))
            idx = len(ordered) - 1 if ordinal == -1 else ordinal - 1
            if 0 <= idx < len(ordered):
                chosen, sc = ordered[idx]
                self.stats["direct_hits"] += 1
                return OcrResult(
                    box=chosen,
                    x=chosen.cx,
                    y=chosen.cy,
                    via="ocr_vision",
                    score=sc,
                    ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    matches_considered=len(scored),
                )

        scored.sort(key=lambda item: (-item[1], round(item[0].y / 12.0), item[0].x, item[0].id))
        top_box, top_score = scored[0]

        # Single clear match (or strong score lead over runner-up): zero LLM/network cost!
        is_ambiguous = len(scored) > 1 and (top_score - scored[1][1]) < self.ambiguity_margin
        if not is_ambiguous:
            self.stats["direct_hits"] += 1
            return OcrResult(
                box=top_box,
                x=top_box.cx,
                y=top_box.cy,
                via="ocr_vision",
                score=top_score,
                ms=round((time.perf_counter() - t0) * 1000.0, 2),
                matches_considered=len(scored),
            )

        # Multiple close OCR matches -> fuse with JEV indexed choice if a chooser is available!
        use_chooser = chooser if chooser is not None else self.chooser
        if use_chooser is not None:
            fused = await self._fuse_with_jev(target, scored, use_chooser, hint_xy=hint_xy)
            if fused is not None:
                self.stats["jev_fused_hits"] += 1
                return OcrResult(
                    box=fused,
                    x=fused.cx,
                    y=fused.cy,
                    via="ocr+jev",
                    score=0.86,
                    ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    matches_considered=len(scored),
                )

        # Ambiguous matches with no JEV disambiguation -> abstain cleanly so Tier 1.8/2 can decide.
        self.stats["misses"] += 1
        return None
