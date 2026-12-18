"""Wave 12 tests: Set-of-Mark (SoM) Visual Tagging Hybrid Grounder (Tier 1.8).

Covers deterministic candidate generation (AX leaves + edge/contour proposals + grid ROIs),
fast JPEG overlay rendering, zero-drift tag-to-box mapping under downscaling, single-pass
multi-picker failover (`gemini-decision-2`, `clef-full:18121`, `rig-vision:8301`,
`blackwell:8111`), and Resolver Tier 1.8 ordering + Tier 2 fallback.
"""

from __future__ import annotations

import asyncio
import io
import json
from typing import Any

import httpx
from PIL import Image, ImageDraw

from freefall.decide.base import Answer
from freefall.live.resolve import Resolver
from freefall.live.som_grounder import (
    DEFAULT_PICKER_ORDER,
    SomGrounder,
    build_som_candidates,
    map_tag_to_box,
    parse_som_tag,
    render_som_overlay,
)
from freefall.types import Frame


def _make_canvas_frame(width: int = 1280, height: int = 720) -> Frame:
    """Synthetic `<canvas>`/WebGL UI with crisp high-contrast non-DOM widgets."""
    img = Image.new("RGB", (width, height), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    # Two distinct canvas buttons (not present in AX/DOM)
    draw.rectangle((140, 120, 300, 180), fill=(30, 64, 175), outline=(15, 23, 42), width=3)
    draw.rectangle((860, 420, 1060, 490), fill=(22, 163, 74), outline=(15, 23, 42), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return Frame(jpeg=buf.getvalue(), width=width, height=height, seq=1, t=1.0, changed=True)


def test_deterministic_som_candidates_from_ax_edges_and_grid():
    frame = _make_canvas_frame(1280, 720)
    ax = [
        {"role": "AXButton", "title": "Close", "x": 20, "y": 20, "w": 64, "h": 28},
        {"role": "AXGroup", "title": "HugeWindow", "x": 0, "y": 0, "w": 1280, "h": 720},  # filtered: >45% area
        {"role": "AXImage", "title": "TinyDot", "x": 5, "y": 5, "w": 4, "h": 4},  # filtered: <12px
    ]
    boxes_a = build_som_candidates(frame, ax_elements=ax, max_boxes=36)
    boxes_b = build_som_candidates(frame, ax_elements=ax, max_boxes=36)

    # 100% deterministic ordering and coordinates across calls
    assert boxes_a == boxes_b
    assert [b.tag for b in boxes_a] == list(range(1, len(boxes_a) + 1))

    sources = {b.source for b in boxes_a}
    assert "ax_leaf" in sources
    assert "edge_contour" in sources
    assert "grid_roi" in sources

    # Verify AX leaf preserved with exact original box
    ax_boxes = [b for b in boxes_a if b.source == "ax_leaf"]
    assert len(ax_boxes) == 1
    assert ax_boxes[0].rect == (20, 20, 64, 28)
    assert ax_boxes[0].label == "Close"

    # Verify edge/contour detector found BOTH synthetic canvas widgets accurately
    contour_boxes = [b for b in boxes_a if b.source == "edge_contour"]
    assert any(abs(b.cx - 220) <= 16 and abs(b.cy - 150) <= 16 for b in contour_boxes)
    assert any(abs(b.cx - 960) <= 16 and abs(b.cy - 455) <= 16 for b in contour_boxes)


def test_overlay_renders_visible_tags_and_maps_with_zero_coordinate_drift():
    # High-res 2560x1440 frame rendered downscaled to max_edge=1280 (0.5x scale)
    frame = _make_canvas_frame(2560, 1440)
    ax = [{"role": "AXButton", "title": "Export WebGL", "x": 1803, "y": 917, "w": 211, "h": 73}]
    boxes = build_som_candidates(frame, ax_elements=ax, max_boxes=24)
    overlay = render_som_overlay(frame, boxes, max_edge=1280, jpeg_quality=75)

    assert overlay.width == 2560 and overlay.height == 1440
    assert overlay.render_width == 1280 and overlay.render_height == 720
    assert overlay.jpeg[:2] == b"\xff\xd8"  # valid JPEG header

    # Confirm rendered JPEG differs visibly from raw resized frame at the drawn outline
    raw_img = Image.open(io.BytesIO(frame.jpeg)).convert("RGB").resize((1280, 720))
    ov_img = Image.open(io.BytesIO(overlay.jpeg)).convert("RGB")
    target_box = next(b for b in boxes if b.label == "Export WebGL")
    px = int(round(target_box.x * 0.5))
    py = int(round(target_box.y * 0.5))
    assert ov_img.getpixel((px, py)) != raw_img.getpixel((px, py))

    # Zero coordinate drift: mapping tag ID back returns exact original 2560x1440 rect & center!
    mapped = map_tag_to_box(overlay, target_box.tag)
    assert mapped is not None
    assert mapped.rect == (1803, 917, 211, 73)
    assert mapped.cx == int(round(1803 + 211 / 2.0))
    assert mapped.cy == int(round(917 + 73 / 2.0))
    assert map_tag_to_box(overlay, 999) is None


def test_parse_som_tag_strict_fail_closed():
    valid = {1, 2, 7, 12}
    assert parse_som_tag("7", valid) == 7
    assert parse_som_tag("[12]", valid) == 12
    assert parse_som_tag("tag 2", valid) == 2
    assert parse_som_tag('{"tag": 7}', valid) == 7
    assert parse_som_tag("none", valid) is None
    assert parse_som_tag("0", valid) is None
    assert parse_som_tag("99", valid) is None
    assert parse_som_tag("", valid) is None
    assert parse_som_tag(True, valid) is None  # type: ignore[arg-type]


class _FakeMultimodalDecider:
    text_only = False

    def __init__(self, choice: str | None = None, *, fail: bool = False):
        self.choice = choice
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    async def decide(self, questions, *, images=None, state=None):
        self.calls.append({"questions": questions, "images": images, "state": state})
        if self.fail:
            raise RuntimeError("gemini-decision-2 unavailable")
        if self.choice is None:
            return [Answer(name=questions[0].name, kind="choice", choice="none", confidence=0.9)]
        return [
            Answer(
                name=questions[0].name,
                kind="choice",
                choice=self.choice,
                confidence=0.94,
                probabilities={self.choice: 0.94},
            )
        ]


def test_som_grounder_picker_cascade_gemini_clef_rig_vision_blackwell():
    frame = _make_canvas_frame(1280, 720)
    ax = [{"role": "AXButton", "title": "Canvas Tool", "x": 500, "y": 300, "w": 90, "h": 40}]
    boxes = build_som_candidates(frame, ax_elements=ax, max_boxes=24)
    wanted_tag = next(b.tag for b in boxes if b.label == "Canvas Tool")

    # 1. Primary `gemini-decision-2` succeeds on single multimodal forward pass
    decider = _FakeMultimodalDecider(choice=str(wanted_tag))
    som_primary = SomGrounder(decider=decider, picker_order=DEFAULT_PICKER_ORDER)
    res1 = asyncio.run(som_primary.locate("Canvas Tool", frame, ax_elements=ax))
    assert res1 is not None
    assert res1.picker == "gemini-decision-2"
    assert res1.tag == wanted_tag
    assert (res1.x, res1.y) == (545, 320)
    assert len(decider.calls) == 1
    assert decider.calls[0]["images"] and decider.calls[0]["images"][0].jpeg[:2] == b"\xff\xd8"

    # 2. Failover chain: gemini-decision-2 errors -> clef-full:18121 errors -> rig-vision:8301 abstains -> blackwell:8111 picks!
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if ":18121/" in str(request.url):
            return httpx.Response(503, text="clef overloaded")
        if ":8301/" in str(request.url):
            return httpx.Response(200, json={"choices": [{"message": {"content": "none"}}]})
        if ":8111/" in str(request.url):
            body = json.loads(request.content)
            assert body["max_tokens"] == 8
            return httpx.Response(200, json={"choices": [{"message": {"content": f"[{wanted_tag}]"}}]})
        return httpx.Response(404)

    async def run_failover():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            som = SomGrounder(
                decider=_FakeMultimodalDecider(fail=True),
                picker_order=("gemini-decision-2", "clef-full:18121", "rig-vision:8301", "blackwell:8111"),
                http_client=client,
            )
            return await som.locate("Canvas Tool", frame, ax_elements=ax)

    res2 = asyncio.run(run_failover())
    assert res2 is not None
    assert res2.picker == "blackwell:8111"
    assert res2.tag == wanted_tag
    assert (res2.x, res2.y) == (545, 320)
    assert len(seen_urls) == 3
    assert ":18121/" in seen_urls[0]
    assert ":8301/" in seen_urls[1]
    assert ":8111/" in seen_urls[2]


class _RecordingPixelGrounder:
    name = "raw-pixel-test"

    def __init__(self, point: tuple[int, int] | None = (999, 555)):
        self.point = point
        self.calls: list[str] = []

    async def locate(self, target: str, frame: Frame) -> tuple[int, int] | None:
        self.calls.append(target)
        return self.point


def test_resolver_tier_1_8_ordering_and_tier_2_fallback():
    frame = _make_canvas_frame(1280, 720)
    call_order: list[str] = []

    async def empty_ax():
        call_order.append("tier0_ax")
        return []

    async def som_hit_picker(target: str, overlay):
        call_order.append("tier1_8_som")
        # Pick the edge_contour box matching our green canvas widget near (960, 455)
        box = next(b for b in overlay.boxes if abs(b.cx - 960) <= 20 and abs(b.cy - 455) <= 20)
        return box.tag, 0.91

    pixel_grounder = _RecordingPixelGrounder(point=(111, 222))
    som_ok = SomGrounder(picker_order=("clef-full:18121",), custom_pickers={"clef-full:18121": som_hit_picker})
    resolver = Resolver(
        ax_query=empty_ax,
        grounder=pixel_grounder,
        frame=lambda: frame,
        chooser=None,
        som_grounder=som_ok,
    )

    found = asyncio.run(resolver.find("green canvas action button", wait_s=0.0))
    assert found is not None
    assert found.via == "som:clef-full:18121"
    assert abs(found.x - 960) <= 20 and abs(found.y - 455) <= 20
    # Tier 1.8 ran BEFORE Tier 2 and prevented raw pixel grounding!
    assert call_order == ["tier0_ax", "tier1_8_som"]
    assert pixel_grounder.calls == []
    assert resolver.stats["som"] == 1
    assert resolver.stats["grounder"] == 0

    # When Tier 1.8 abstains (returns None), Resolver falls back cleanly to Tier 2 raw pixel grounder
    call_order.clear()

    async def som_abstain(target: str, overlay):
        call_order.append("tier1_8_som_miss")
        return None, 0.0

    som_miss = SomGrounder(picker_order=("rig-vision:8301",), custom_pickers={"rig-vision:8301": som_abstain})
    resolver_fb = Resolver(
        ax_query=empty_ax,
        grounder=pixel_grounder,
        frame=lambda: frame,
        chooser=None,
        som_grounder=som_miss,
    )
    found_fb = asyncio.run(resolver_fb.find("obscure shader knob", wait_s=0.0))
    assert found_fb is not None
    assert found_fb.via == "grounder:raw-pixel-test"
    assert (found_fb.x, found_fb.y) == (111, 222)
    assert call_order == ["tier0_ax", "tier1_8_som_miss"]
    assert pixel_grounder.calls == ["obscure shader knob"]
    assert resolver_fb.stats["grounder"] == 1

    # When Tier 0 AX matches directly, Tier 1.8 is NEVER called
    async def matching_ax():
        return [{"role": "AXButton", "title": "Submit Order", "x": 100, "y": 200, "w": 80, "h": 30}]

    som_unused = SomGrounder(picker_order=("clef-full:18121",), custom_pickers={"clef-full:18121": som_hit_picker})
    resolver_ax = Resolver(
        ax_query=matching_ax,
        grounder=pixel_grounder,
        frame=lambda: frame,
        chooser=None,
        som_grounder=som_unused,
    )
    found_ax = asyncio.run(resolver_ax.find("Submit Order", wait_s=0.0))
    assert found_ax is not None
    assert found_ax.via == "ax"
    assert som_unused.stats["calls"] == 0
