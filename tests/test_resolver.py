"""Core Resolver tier-ordering tests across all 6 tiers:
Tier 0 (AX/DOM) -> Tier 1 (JEV choice) -> Tier 1.5 (Local OCR) -> Tier 1.8 (SoM) -> Tier 2 (Pixel).
"""

from __future__ import annotations

import asyncio

from freefall.live.ocr_grounder import LocalOcrGrounder, OcrBox
from freefall.live.resolve import Resolver
from freefall.live.som_grounder import SomBox, SomResult
from freefall.types import Frame


def _blank_frame() -> Frame:
    return Frame(jpeg=b"\xff\xd8\xff\xd9", width=1280, height=720, seq=1, t=1.0, changed=True)


def test_resolver_falls_through_tiers_in_strict_cost_order():
    order: list[str] = []
    frame = _blank_frame()

    async def empty_ax():
        order.append("tier0_ax")
        return []

    def miss_ocr(_f: Frame) -> list[OcrBox]:
        order.append("tier1_5_ocr")
        return [OcrBox.make("Unrelated", 10, 10, 60, 20, confidence=0.9)]

    class _SomHit:
        async def locate(self, target, f, *, ax_elements=None):
            order.append("tier1_8_som")
            box = SomBox(tag=1, x=400, y=300, w=80, h=40, source="edge_contour", label=target)
            return SomResult(tag=1, box=box, x=box.cx, y=box.cy, picker="clef-full:18121", confidence=0.9, ms=12.0, candidate_count=1, render_ms=2.0)

    class _PixelSpy:
        name = "pixel-test"

        async def locate(self, target, f):
            order.append("tier2_pixel")
            return (12, 34)

    r = Resolver(
        ax_query=empty_ax,
        grounder=_PixelSpy(),
        frame=lambda: frame,
        ocr_grounder=LocalOcrGrounder(extract_fn=miss_ocr),
        som_grounder=_SomHit(),
    )
    found = asyncio.run(r.find("Shader Node", wait_s=0.0))
    assert found is not None
    assert found.via == "som:clef-full:18121"
    assert (found.x, found.y) == (440, 320)
    assert order == ["tier0_ax", "tier1_5_ocr", "tier1_8_som"]
    assert r.stats["som"] == 1
    assert r.stats["grounder"] == 0


def test_resolver_tier_0_ax_short_circuits_all_downstream_tiers():
    order: list[str] = []
    frame = _blank_frame()

    async def ax_hit():
        order.append("tier0_ax")
        return [{"role": "AXButton", "title": "Save Draft", "x": 100, "y": 200, "w": 80, "h": 30}]

    def ocr_spy(_f: Frame) -> list[OcrBox]:
        order.append("tier1_5_ocr")
        return []

    r = Resolver(
        ax_query=ax_hit,
        grounder=None,
        frame=lambda: frame,
        ocr_grounder=LocalOcrGrounder(extract_fn=ocr_spy),
    )
    found = asyncio.run(r.find("Save Draft", wait_s=0.0))
    assert found is not None
    assert found.via == "ax"
    assert (found.x, found.y) == (140, 215)
    assert order == ["tier0_ax"]
