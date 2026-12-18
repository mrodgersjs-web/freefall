"""Wave 15 tests: Sub-30ms Local Apple Vision OCR / Text-Box Grounding (Tier 1.5)
with zero LLM/network cost and JEV indexed fusion for multiple OCR matches.
"""

from __future__ import annotations

import asyncio
import io
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from freefall.decide.base import Answer
from freefall.live.ocr_grounder import (
    LocalOcrGrounder,
    OcrBox,
    format_ocr_jev_option,
    score_ocr_match,
    stable_ocr_id,
    vision_ocr_available,
)
from freefall.live.resolve import Resolver
from freefall.types import Frame


def _make_text_frame(labels: list[tuple[str, int, int]], width: int = 1280, height: int = 720, seq: int = 1) -> Frame:
    img = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 28)
    except Exception:
        font = ImageFont.load_default()
    for text, x, y in labels:
        draw.rectangle((x - 16, y - 10, x + 230, y + 42), fill=(255, 255, 255), outline=(30, 41, 59), width=2)
        draw.text((x, y), text, fill=(15, 23, 42), font=font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return Frame(jpeg=buf.getvalue(), width=width, height=height, seq=seq, t=float(seq), changed=True)


def test_stable_ocr_id_and_proximity_confidence_scoring():
    id_a = stable_ocr_id("Export PDF", 150, 200, 120, 24)
    id_b = stable_ocr_id("Export PDF", 151, 201, 120, 24)  # 1px jitter -> same stable ID
    id_c = stable_ocr_id("Export PDF", 750, 500, 120, 24)  # different location -> distinct ID
    assert id_a == id_b
    assert id_a != id_c
    assert id_a.startswith("ocr:")

    near = OcrBox.make("Save", 100, 100, 70, 26, confidence=0.95)
    far = OcrBox.make("Save", 1050, 620, 70, 26, confidence=0.95)
    assert score_ocr_match("Save", near, hint_xy=(120, 110)) > score_ocr_match("Save", far, hint_xy=(120, 110))
    opt = format_ocr_jev_option(1, near, hint_xy=(120, 110))
    assert "[1] ocr_text 'Save'" in opt
    assert f"id={near.id}" in opt
    assert "conf=0.95" in opt
    assert "dist=" in opt


def test_local_ocr_direct_zero_llm_match_ordinals_and_frame_cache():
    frame = _make_text_frame([("Export PDF", 150, 160)], seq=7)
    extract_calls = {"n": 0}

    def fake_extract(_f: Frame) -> list[OcrBox]:
        extract_calls["n"] += 1
        return [
            OcrBox.make("Export PDF", 150, 160, 140, 28, confidence=0.92),
            OcrBox.make("Delete", 150, 300, 90, 26, confidence=0.90),
            OcrBox.make("Delete", 150, 420, 90, 26, confidence=0.90),
        ]

    grounder = LocalOcrGrounder(extract_fn=fake_extract, chooser=None)

    # 1. Single clear hit resolves with ZERO LLM/chooser cost
    hit = asyncio.run(grounder.locate("Export PDF button", frame))
    assert hit is not None
    assert hit.via == "ocr_vision"
    assert (hit.x, hit.y) == (220, 174)
    assert extract_calls["n"] == 1

    # 2. Second lookup on same frame hits single-frame cache (extract_calls unchanged) + resolves ordinal!
    second_del = asyncio.run(grounder.locate("second Delete", frame))
    assert second_del is not None
    assert second_del.via == "ocr_vision"
    assert (second_del.x, second_del.y) == (195, 433)
    assert extract_calls["n"] == 1
    assert grounder.stats["cache_hits"] == 1
    assert grounder.stats["direct_hits"] == 2

    # 3. Ambiguous multi-match without chooser fails closed (None) so downstream tiers can disambiguate
    ambig = asyncio.run(grounder.locate("Delete", frame))
    assert ambig is None


class _MockJevChooser:
    def __init__(self, pick_substr: str):
        self.pick_substr = pick_substr
        self.calls: list[dict[str, Any]] = []

    async def decide(self, questions, *, text: str = "", images=(), state=None):
        q = questions[0]
        self.calls.append({"question": q, "state": state})
        chosen = next((o for o in (q.options or []) if self.pick_substr in o), "none of these")
        return [Answer(name=q.name, kind="choice", choice=chosen, confidence=0.93, probabilities={chosen: 0.93})]


def test_local_ocr_fuses_multiple_matches_with_jev_indexed_choice():
    frame = _make_text_frame([], seq=9)
    row1 = OcrBox.make("Apply", 200, 180, 80, 28, confidence=0.91)
    row2 = OcrBox.make("Apply", 200, 440, 80, 28, confidence=0.91)
    chooser = _MockJevChooser(pick_substr=row2.id)

    grounder = LocalOcrGrounder(extract_fn=lambda _f: [row1, row2], chooser=chooser)
    hit = asyncio.run(grounder.locate("Apply", frame, hint_xy=(220, 450)))
    assert hit is not None
    assert hit.via == "ocr+jev"
    assert hit.box.id == row2.id
    assert (hit.x, hit.y) == (row2.cx, row2.cy)
    assert grounder.stats["jev_fused_hits"] == 1
    assert len(chooser.calls) == 1
    assert chooser.calls[0]["state"]["indexed_action_space"] is True
    assert len(chooser.calls[0]["state"]["ocr_candidates"]) == 2


@pytest.mark.skipif(not vision_ocr_available(), reason="Apple Vision.framework unavailable on this host")
def test_live_macos_vision_ocr_smoke_sub_30ms_on_apple_silicon():
    frame_warm = _make_text_frame([("Export PDF", 160, 160), ("Confirm Transfer", 640, 440)], seq=101)
    frame_timed = _make_text_frame([("Export PDF", 160, 160), ("Confirm Transfer", 640, 440)], seq=102)
    grounder = LocalOcrGrounder(accurate=False)

    # First call warms Apple Vision Neural Engine pipeline
    warm = asyncio.run(grounder.locate("Export PDF", frame_warm))
    assert warm is not None and warm.via == "ocr_vision"
    assert abs(warm.x - 235) <= 45 and abs(warm.y - 174) <= 25

    # Timed warm call on a fresh frame proves sub-30ms local Vision OCR with zero LLM/network cost
    hit = asyncio.run(grounder.locate("Confirm Transfer", frame_timed))
    assert hit is not None and hit.via == "ocr_vision"
    assert abs(hit.x - 745) <= 65 and abs(hit.y - 454) <= 25
    assert hit.ms < 30.0, f"expected <30ms warm Apple Vision OCR, got {hit.ms}ms"


def test_resolver_tier_1_5_runs_after_ax_dom_and_before_som_and_pixel_grounder():
    frame = _make_text_frame([("Render Video", 300, 260)], seq=21)
    trace: list[str] = []

    async def empty_ax():
        trace.append("tier0_ax")
        return []

    def ocr_extract(_f: Frame) -> list[OcrBox]:
        trace.append("tier1_5_ocr")
        return [OcrBox.make("Render Video", 300, 260, 150, 28, confidence=0.95)]

    class _SomSpy:
        async def locate(self, target, f, *, ax_elements=None):
            trace.append("tier1_8_som")
            return None

    class _PixelSpy:
        name = "pixel-spy"

        async def locate(self, target, f):
            trace.append("tier2_pixel")
            return (999, 999)

    resolver = Resolver(
        ax_query=empty_ax,
        grounder=_PixelSpy(),
        frame=lambda: frame,
        chooser=None,
        ocr_grounder=LocalOcrGrounder(extract_fn=ocr_extract),
        som_grounder=_SomSpy(),
    )
    found = asyncio.run(resolver.find("Render Video", wait_s=0.0))
    assert found is not None
    assert found.via == "ocr_vision"
    assert (found.x, found.y) == (375, 274)
    # Tier 1.5 resolved before Tier 1.8 SoM and Tier 2 Pixel were ever invoked!
    assert trace == ["tier0_ax", "tier1_5_ocr"]
    assert resolver.stats["ocr"] == 1
    assert resolver.stats["som"] == 0
    assert resolver.stats["grounder"] == 0
