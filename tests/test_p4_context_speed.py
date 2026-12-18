"""P4 context & vision speed regression tests.

Verifies:
- Adaptive ROI crop around localized `changed_rect` keeps exact global Mapping
  coordinates and cuts vision tokens by >= 45%.
- Adaptive resolution ladder (`1280 -> 1024 -> 896`) scales ElementTable rects
  in lockstep and snaps back to full 1280px on turn 1, stalls, or escalation.
- Sliding-window AX-tree diff compression + bounded confirmed history cut
  50-step context tokens by >= 65% while emitting periodic keyframes and full
  tables on app switch / escalation.
- Speculative keep-alive warm-up touches only direct LAN/WireGuard peers and
  sends zero requests to remote cloud endpoints.
"""

from __future__ import annotations

import asyncio
import io

import pytest
from PIL import Image, ImageDraw

from freefall.act.executor import Executor
from freefall.act.mapping import Mapping
from freefall.brain.context_speed import (
    SlidingContextCompressor,
    adapt_frame_and_table,
    estimate_text_tokens,
    vision_tokens_estimate,
)
from freefall.brain.loop import Brain, BrainConfig
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.rig_edge import RigEdgeDecider
from freefall.elements import ElementTable
from freefall.providers.fake import FakeProvider
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame


def _make_jpeg(width: int = 1280, height: int = 720) -> bytes:
    img = Image.new("RGB", (width, height), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, width - 20, 70], fill=(32, 36, 44))
    draw.rectangle([820, 420, 920, 460], fill=(22, 163, 74))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _make_table(seq: int, n_elements: int = 80, dynamic_val: str = "step0") -> ElementTable:
    els = {}
    for i in range(1, n_elements + 1):
        els[i] = {
            "role": "AXButton" if i % 3 else "AXTextField",
            "title": f"Control {i}" if i > 2 else f"Dynamic {i} {dynamic_val}",
            "value": dynamic_val if i == 1 else None,
            "x": (i * 13) % 1100,
            "y": (i * 19) % 640,
            "w": 80,
            "h": 28,
            "enabled": True,
        }
    return ElementTable(table=f"t{seq}", frame_seq=seq, width=1280, height=720, elements=els)


def test_adaptive_roi_preserves_global_mapping_and_cuts_vision_tokens():
    jpeg = _make_jpeg(1280, 720)
    disp = DisplayGeometry(display_id=1, x=0.0, y=0.0, width_pt=1440.0, height_pt=810.0, scale=2.0)
    frame = Frame(
        jpeg=jpeg,
        width=1280,
        height=720,
        t=1.0,
        seq=2,
        display=disp,
        meta={"changed_rect": [820, 420, 100, 40]},
    )

    # Turn 1 must stay full resolution.
    f1, _, s1 = adapt_frame_and_table(frame, None, turn=1)
    assert s1["mode"] == "full" and (f1.width, f1.height) == (1280, 720)

    # Turn 2 with localized changed_rect produces ROI crop with exact Mapping parity.
    roi, _, s2 = adapt_frame_and_table(frame, None, turn=2)
    assert s2["mode"] == "roi"
    assert s2["out_vision_tok"] < s2["orig_vision_tok"] * 0.55

    x0, y0, _, _ = roi.meta["roi_box"]
    # Target point (870, 440) in original frame -> (870 - x0, 440 - y0) in ROI.
    gx_orig, gy_orig = Mapping.for_frame(frame).to_global(870, 440)
    gx_roi, gy_roi = Mapping.for_frame(roi).to_global(870 - x0, 440 - y0)
    assert abs(gx_orig - gx_roi) <= 1.5
    assert abs(gy_orig - gy_roi) <= 1.5

    # Stall or escalation snaps straight back to full 1280x720.
    f_stall, _, s_stall = adapt_frame_and_table(frame, None, turn=4, repeat_streak=1)
    f_esc, _, s_esc = adapt_frame_and_table(frame, None, turn=4, escalated=True)
    assert s_stall["mode"] == "full" and (f_stall.width, f_stall.height) == (1280, 720)
    assert s_esc["mode"] == "full" and (f_esc.width, f_esc.height) == (1280, 720)


def test_adaptive_scaling_keeps_element_table_aligned():
    jpeg = _make_jpeg(1280, 720)
    frame = Frame(jpeg=jpeg, width=1280, height=720, t=2.0, seq=3)
    table = ElementTable(
        table="t3",
        frame_seq=3,
        width=1280,
        height=720,
        elements={7: {"role": "AXButton", "title": "Delete", "x": 640, "y": 360, "w": 120, "h": 40, "enabled": True}},
    )

    # With AX table present, turn 2 uses deep 896 scale and scales rects in lockstep.
    f2, t2, s2 = adapt_frame_and_table(frame, table, turn=2)
    assert s2["mode"] == "scaled_896"
    assert f2.width == 896 and f2.height == 504
    assert t2 is not None and t2.width == 896 and t2.height == 504
    assert t2.table == "t3"
    el = t2.get(7)
    assert el is not None
    assert el["x"] == round(640 * 896 / 1280)
    assert el["y"] == round(360 * 504 / 720)
    assert s2["out_vision_tok"] < s2["orig_vision_tok"] * 0.55

    # Without AX table or changed_rect, turn 2 -> 1024 and turn 6 -> 896.
    f_steady, _, s_steady = adapt_frame_and_table(frame, None, turn=2)
    f_deep, _, s_deep = adapt_frame_and_table(frame, None, turn=6)
    assert s_steady["mode"] == "scaled_1024" and f_steady.width == 1024
    assert s_deep["mode"] == "scaled_896" and f_deep.width == 896
    assert vision_tokens_estimate(f_deep.width, f_deep.height) < vision_tokens_estimate(f_steady.width, f_steady.height)


def test_sliding_window_ax_diff_and_history_50_step_reduction():
    comp = SlidingContextCompressor(keyframe_interval=8, history_window=6)
    raw_tokens = 0
    comp_tokens = 0
    compressed_turns = 0

    for step in range(1, 51):
        tbl = _make_table(step, n_elements=80, dynamic_val=f"s{step}")
        raw_lines = tbl.lines("pixels")
        out_lines, stats = comp.compress_elements(tbl, "pixels", turn=step)
        assert out_lines is not None
        raw_tokens += estimate_text_tokens("\n".join(raw_lines))
        comp_tokens += estimate_text_tokens("\n".join(out_lines))
        if stats["ax_compressed"]:
            compressed_turns += 1

    # 50-step AX token reduction must exceed 65%.
    assert compressed_turns >= 40
    assert comp_tokens < raw_tokens * 0.35

    # App switch (<50% overlap) triggers full table refresh automatically.
    switched = ElementTable(
        table="t51",
        frame_seq=51,
        width=1280,
        height=720,
        elements={
            500 + i: {"role": "AXButton", "title": f"NewApp {i}", "x": 100, "y": 100, "w": 50, "h": 20}
            for i in range(20)
        },
    )
    out_sw, st_sw = comp.compress_elements(switched, "pixels", turn=51)
    assert st_sw["ax_compressed"] is False and len(out_sw or []) == 20

    # Confirmed command sliding window bounds history at O(1).
    hist = [f"click {i} {i}" for i in range(50)]
    folded = comp.compress_confirmed(hist)
    assert len(folded) == 7
    assert "44 earlier steps" in folded[0]
    assert folded[-1] == "click 49 49"


def test_speculative_warm_strictly_direct_lan_no_cloud_requests(monkeypatch):
    seen: list[str] = []

    class FakeClient:
        async def get(self, url, headers=None, timeout=None):
            seen.append(url)

    monkeypatch.setattr("freefall.providers.openai_compatible.client", lambda base_url: FakeClient())
    monkeypatch.setattr("freefall.decide.rig_edge.client", lambda base_url: FakeClient())

    p_lan = OpenAICompatibleProvider(
        "looped-qwen38-flash-next-t3",
        None,
        "http://100.67.126.117:8112/v1",
        vendor="ollama",
        fallback_base_urls=["http://100.67.126.117:8111/v1", "https://openrouter.ai/api/v1"],
    )
    p_cloud = OpenAICompatibleProvider("gpt-5", "key", "https://api.openai.com/v1", vendor="openai-compatible")
    dec_lan = RigEdgeDecider("auto", base_url="http://100.100.57.82:18091/v1")
    dec_cloud = RigEdgeDecider("auto", base_url="https://api.example.com/v1")

    async def run():
        await p_lan.warm(include_fallbacks=True)
        await p_cloud.warm(include_fallbacks=True)
        await dec_lan.warm()
        await dec_cloud.warm()

    asyncio.run(run())
    assert seen == [
        "http://100.67.126.117:8112/v1/models",
        "http://100.67.126.117:8111/v1/models",
        "http://100.100.57.82:18091/v1/models",
    ]


def test_brain_50_step_run_reduces_vision_and_context_tokens_vs_baseline():
    jpeg = _make_jpeg(1280, 720)

    class NoopBackend:
        def post(self, *a, **kw):
            pass

    class FixedElements:
        def __init__(self):
            self.step = 0

        async def wait_for(self, seq: int, width: int, height: int):
            self.step += 1
            return _make_table(seq, n_elements=70, dynamic_val=f"s{self.step}")

    def run_50(optimized: bool) -> tuple[float, float]:
        clock = SessionClock()
        ring = FrameRing()
        ring.push(Frame(seq=1, t=0.0, width=1280, height=720, jpeg=jpeg, changed=True))
        ks = KillSwitch()
        ex = Executor(NoopBackend(), clock, ks, live=False)
        gate = SafetyGate(decider=None)
        scripts = [f"click {100 + i} {100 + (i % 50)}\n" for i in range(49)] + ['done "finished 50 steps"\n']
        prov = FakeProvider(model="sim", script=scripts)
        events: list[dict] = []

        class CapTelemetry:
            def event(self, kind, **kw):
                events.append({"type": kind, **kw})

            def close(self):
                pass

        b = Brain(
            provider=prov,
            decider=None,
            ring=ring,
            executor=ex,
            gate=gate,
            clock=clock,
            telemetry=CapTelemetry(),
            killswitch=ks,
            elements=FixedElements(),
            config=BrainConfig(
                dry_run=True,
                max_turns=55,
                verify_done=False,
                adaptive_vision=optimized,
                ax_diff_compression=optimized,
            ),
        )
        res = asyncio.run(b.run("execute 50-step workflow"))
        assert res.status == "done"
        turns = [e for e in events if e.get("type") == "turn"]
        assert len(turns) == 50
        avg_v = sum(e["vision_tokens_est"] for e in turns) / len(turns)
        avg_c = sum(e["context_tokens_est"] for e in turns) / len(turns)
        return avg_v, avg_c

    base_v, base_c = run_50(False)
    opt_v, opt_c = run_50(True)
    assert opt_v < base_v * 0.55
    assert opt_c < base_c * 0.45
