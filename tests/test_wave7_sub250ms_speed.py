"""Wave 7 sub-250ms speed regression tests: KV prefix stability, SSE line-1 dispatch, perceptual diff."""

from __future__ import annotations

import asyncio
import io

import httpx
import pytest
from PIL import Image, ImageDraw

from freefall.act.mapping import Mapping
from freefall.brain.context_speed import (
    adapt_frame_and_table,
    adaptive_jpeg_quality,
    perceptual_frame_diff,
    vision_tokens_estimate,
)
from freefall.brain.prompt import BACKGROUND_HINT, build_context, split_context, system_prompt
from freefall.decide.fake import FakeDecider
from freefall.elements import ElementTable
from freefall.providers import _http
from freefall.providers.base import StreamTiming
from freefall.providers.openai_compatible import OpenAICompatibleProvider, build_payload
from freefall.types import DisplayGeometry, Frame, Message
from test_brain import _live


def _render_ui(width: int = 1280, height: int = 720, *, badge: tuple[int, int, int] = (22, 163, 74), dense: bool = False) -> bytes:
    img = Image.new("RGB", (width, height), (242, 244, 248))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 44], fill=(28, 32, 40))
    d.rectangle([820, 420, 940, 464], fill=badge)
    if dense:
        for y in range(60, height - 40, 18):
            for x in range(20, width - 40, 32):
                d.rectangle([x, y, x + 20, y + 8], fill=(30, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=78)
    return buf.getvalue()


# ------------------------------------------------------------------ 1. KV-Cache Prefix Stabilization
def test_wave7_system_prompt_and_static_prefix_byte_identical_across_turns() -> None:
    p1 = system_prompt("pixels", elements=True, platform="macos", app_client=True)
    p2 = system_prompt("pixels", elements=True, platform="macos", app_client=True)
    assert p1 is p2 and p1.encode("utf-8") == p2.encode("utf-8")

    disp = DisplayGeometry(1, 0.0, 0.0, 1440.0, 810.0, 2.0)
    prefixes: list[str] = []
    tails: list[str] = []
    for turn in range(1, 6):
        frame = Frame(b"\xff\xd8jpeg", 1280, 720, t=10.0 + turn * 1.37, seq=turn, display=disp)
        prefix, tail = split_context(
            task="Click the Submit button",
            frame=frame,
            turn=turn,
            max_turns=6,
            held="none" if turn % 2 else "shift",
            confirmed=[f"click {100 + i} 200" for i in range(turn)],
            feedback=[f"step {turn} ok"],
            cursor_px=(200 + turn * 10, 300 + turn * 5),
            hints=[BACKGROUND_HINT],
            dry_run=True,
            elements=[f'#1 button "Submit" @ {880 + turn} 442'],
            app_notes=("Safari", ["Use keyboard shortcuts"]),
        )
        prefixes.append(prefix)
        tails.append(tail)
        # Dynamic timestamp, cursor, AX elements, history, and turn must live ONLY in tail.
        assert f"captured at t={frame.t:.2f}s" not in prefix
        assert f"captured at t={frame.t:.2f}s" in tail
        assert f"Turn {turn} of 6" not in prefix
        assert f"Turn {turn} of 6" in tail
        assert "Elements (" not in prefix and "Elements (" in tail
        assert "Mode: dry-run" in prefix and BACKGROUND_HINT in prefix
        assert build_context(
            task="Click the Submit button",
            frame=frame,
            turn=turn,
            max_turns=6,
            held="none" if turn % 2 else "shift",
            confirmed=[f"click {100 + i} 200" for i in range(turn)],
            feedback=[f"step {turn} ok"],
            cursor_px=(200 + turn * 10, 300 + turn * 5),
            hints=[BACKGROUND_HINT],
            dry_run=True,
            elements=[f'#1 button "Submit" @ {880 + turn} 442'],
            app_notes=("Safari", ["Use keyboard shortcuts"]),
        ) == f"{prefix}\n{tail}"

    assert len(set(prefixes)) == 1, "static user prefix must stay byte-identical across all turns"
    assert len(set(tails)) == 5, "dynamic per-turn state must live in the tail"


def test_wave7_build_payload_places_static_prefix_before_image_and_lan_cache_prompt() -> None:
    frame = Frame(_render_ui(512, 320), 512, 320, t=1.0, seq=1)
    prefix = "Task: Open Settings\nMode: dry-run."
    tail = "Screenshot: 512x320 px, captured at t=1.00s\nTurn 2 of 6."
    msg = Message("user", f"{prefix}\n{tail}", prefix_len=len(prefix) + 1)

    p = build_payload("looped-qwen38-flash-next-t3", [Message("system", "sys"), msg], [frame], 128)
    parts = p["messages"][-1]["content"]
    assert isinstance(parts, list) and len(parts) == 3
    assert parts[0] == {"type": "text", "text": prefix}
    assert parts[1]["type"] == "image_url"
    assert parts[2] == {"type": "text", "text": tail}

    # Direct LAN Blackwell server enables KV anchor + cache_prompt; remote cloud does not.
    lan = OpenAICompatibleProvider("looped-qwen38-flash-next-t3", None, "http://100.67.126.117:8111/v1", reasoning_effort="none")
    cloud = OpenAICompatibleProvider("gpt-6-luna", "sk-test", "https://api.openai.com/v1")
    assert lan.supports_kv_anchor is True
    assert cloud.supports_kv_anchor is False
    lan_payload = lan.payload([Message("system", "sys"), msg], [frame], 64)
    cloud_payload = cloud.payload([Message("system", "sys"), msg], [frame], 64)
    assert lan_payload["cache_prompt"] is True
    assert lan_payload["chat_template_kwargs"] == {"enable_thinking": False}
    assert "cache_prompt" not in cloud_payload


# ------------------------------------------------------------------ 2. Streaming SSE First-Line Action Dispatch
def test_wave7_openai_compatible_sse_flushes_first_line_and_records_cached_tokens() -> None:
    events = [
        'data: {"choices":[{"delta":{"content":"click 500 300\\nwait 200\\n"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"done \\"ok\\""}}],"usage":{"prompt_tokens":1800,"completion_tokens":12,"prompt_tokens_details":{"cached_tokens":1710}}}\n\n',
        "data: [DONE]\n\n",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join(events).encode("utf-8"))

    async def go():
        _http._clients.clear()
        loop = asyncio.get_running_loop()
        url = "http://100.67.126.117:8111/v1"
        c = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        _http._clients[url] = (loop, c)
        try:
            prov = OpenAICompatibleProvider("looped-qwen38-flash-next-t3", None, url)
            chunks = [ch async for ch in prov.stream([Message("user", "go")])]
            lines = [ln async for ln in prov.stream_lines([Message("user", "go")])]
            return chunks, lines, prov.timing
        finally:
            await c.aclose()
            _http._clients.clear()

    chunks, lines, timing = asyncio.run(go())
    assert chunks[0] == "click 500 300\n"
    assert chunks[1] == "wait 200\n"
    assert lines == ["click 500 300", "wait 200", 'done "ok"']
    assert timing.first_token_at is not None
    assert timing.first_line_at is not None
    assert timing.cached_tokens == 1710
    assert timing.prefix_cache_ratio == pytest.approx(0.95)


def test_wave7_brain_dispatches_first_line_while_remaining_sse_tokens_stream() -> None:
    """Line 1 must parse, pass SafetyGate, and dispatch BEFORE line 2 finishes streaming."""

    class _GatedStreamProvider:
        name = "openai-compatible:blackwell"
        supports_images = True
        supports_audio_in = False
        supports_kv_anchor = True

        def __init__(self, line1_ran: asyncio.Event, release_tail: asyncio.Event) -> None:
            self.line1_ran = line1_ran
            self.release_tail = release_tail
            self.timing = StreamTiming()
            self.dispatched_before_tail = False

        async def stream(self, messages, images=(), max_tokens=256):
            self.timing = StreamTiming()
            self.timing.mark_headers()
            self.timing.mark_token()
            yield "click 500 "
            yield "300\n"
            self.timing.mark_first_line()
            # Wait for Brain's dispatcher to execute line 1 while stream is still open!
            await asyncio.wait_for(self.line1_ran.wait(), timeout=2.0)
            self.dispatched_before_tail = True
            await self.release_tail.wait()
            yield 'done "clicked"\n'
            self.timing.input_tokens = 1800
            self.timing.cached_tokens = 1710
            self.timing.output_tokens = 14
            self.timing.mark_done()

    async def go():
        line1_ran = asyncio.Event()
        release_tail = asyncio.Event()
        brain, _, backend, _ = _live(
            "",
            decider=FakeDecider({"risk": 0.0, "step_done": 0.99}),
            max_turns=1,
            early_done_threshold=None,
            verify_done=False,
        )
        prov = _GatedStreamProvider(line1_ran, release_tail)
        brain.provider = prov
        orig_execute = brain.executor.execute

        async def spying_execute(cmd, frame):
            res = await orig_execute(cmd, frame)
            if cmd.verb == "click":
                brain.ring.push(Frame(frame.jpeg, frame.width, frame.height, t=brain.clock.now() + 0.01, seq=frame.seq + 1, changed=True))
                line1_ran.set()
                release_tail.set()
            return res

        brain.executor.execute = spying_execute
        res = await brain.run("Click the button")
        return res, prov, backend

    res, prov, backend = asyncio.run(go())
    assert res.status == "done"
    assert prov.dispatched_before_tail is True, "line 1 must execute BEFORE remaining tokens finish streaming"
    assert sum(1 for e in backend.posted if e.kind == "mouse_down") == 1


# ------------------------------------------------------------------ 3. Perceptual Frame-Diff + Adaptive ROI/JPEG
def test_wave7_perceptual_frame_diff_derives_roi_and_cuts_vision_tokens_2_to_4x() -> None:
    disp = DisplayGeometry(1, 0.0, 0.0, 1440.0, 810.0, 2.0)
    prev_jpeg = _render_ui(1280, 720, badge=(22, 163, 74))
    curr_jpeg = _render_ui(1280, 720, badge=(220, 38, 38))  # only 120x44 button changed!

    prev_frame = Frame(prev_jpeg, 1280, 720, t=1.0, seq=1, display=disp)
    curr_frame = Frame(curr_jpeg, 1280, 720, t=2.0, seq=2, display=disp)  # NO client changed_rect!

    # 1. Localized change -> perceptual diff automatically derives ROI crop (>=3x token reduction).
    roi_frame, _, stats = adapt_frame_and_table(curr_frame, None, turn=2, prev_frame=prev_frame)
    assert stats["mode"] == "roi"
    assert stats["changed_ratio"] is not None and 0.0 < stats["changed_ratio"] < 0.05
    ratio_reduction = stats["orig_vision_tok"] / float(stats["out_vision_tok"])
    assert ratio_reduction >= 3.0, f"expected >=3x vision token reduction, got {ratio_reduction:.2f}x"

    # Global coordinate mapping must stay accurate within 1.5pt for click target center (880, 442).
    x0, y0, _, _ = roi_frame.meta["roi_box"]
    gx_orig, gy_orig = Mapping.for_frame(curr_frame).to_global(880, 442)
    gx_roi, gy_roi = Mapping.for_frame(roi_frame).to_global(880 - x0, 442 - y0)
    assert abs(gx_orig - gx_roi) <= 1.5
    assert abs(gy_orig - gy_roi) <= 1.5

    # 2. Static frame (identical screen) -> perceptual_static 640px (~4x token reduction + unchanged_visual=True).
    same_frame = Frame(prev_jpeg, 1280, 720, t=3.0, seq=3, display=disp)
    static_frame, _, s_static = adapt_frame_and_table(same_frame, None, turn=3, prev_frame=prev_frame)
    assert s_static["mode"] == "perceptual_static"
    assert s_static["unchanged_visual"] is True
    assert s_static["orig_vision_tok"] / float(s_static["out_vision_tok"]) >= 3.5
    assert static_frame.width == 640

    # 3. With AX table present + small perceptual change -> perceptual_scaled_768 (>2.5x reduction, rects aligned).
    tbl = ElementTable(
        table="t2",
        frame_seq=2,
        width=1280,
        height=720,
        elements={1: {"role": "AXButton", "title": "Submit", "x": 820, "y": 420, "w": 120, "h": 44, "enabled": True}},
    )
    scaled_frame, scaled_tbl, s_tbl = adapt_frame_and_table(curr_frame, tbl, turn=2, prev_frame=prev_frame)
    assert s_tbl["mode"] == "perceptual_scaled_768"
    assert scaled_frame.width == 768 and scaled_frame.height == 432
    assert s_tbl["orig_vision_tok"] / float(s_tbl["out_vision_tok"]) >= 2.5
    assert scaled_tbl is not None and scaled_tbl.get(1)["x"] == round(820 * 768 / 1280)

    # 4. Adaptive JPEG quality preserves sharpness on dense text vs flat desktops.
    flat_img = Image.open(io.BytesIO(_render_ui(640, 360, dense=False)))
    dense_img = Image.open(io.BytesIO(_render_ui(640, 360, dense=True)))
    assert adaptive_jpeg_quality(dense_img) > adaptive_jpeg_quality(flat_img)
    assert vision_tokens_estimate(scaled_frame.width, scaled_frame.height) == s_tbl["out_vision_tok"]

    # 5. Direct perceptual_frame_diff check returns (0.0, None) on identical images.
    r_same, rect_same = perceptual_frame_diff(flat_img, flat_img)
    assert r_same == 0.0 and rect_same is None
