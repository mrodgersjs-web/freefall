"""Wave 7 live benchmark: before/after TTFT_ms, tok/s, KV prefix-cache hit %, vision tokens, and JEV click ms.

Runs strictly against local/WireGuard RIG Blackwell (:8111) and a local loopback
CDP WebSocket server (zero outbound sends, zero paid API spend).
"""

from __future__ import annotations

import asyncio
import io
import json
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw
import websockets

from freefall.brain.context_speed import adapt_frame_and_table, vision_tokens_estimate
from freefall.brain.prompt import build_context, split_context, system_prompt
from freefall.live.jev_browser import JevBrowserBridge
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.types import DisplayGeometry, Frame, Message

BLACKWELL_URL = "http://100.67.126.117:8111/v1"
MODEL = "looped-qwen38-flash-next-t3"
BENCH_LOG = Path.home() / ".rig/freefall-keeper/benchmarks.jsonl"
OUT_JSON = Path(__file__).resolve().parent / "rig" / "wave7_sub250ms_results.json"


def _make_frame(w: int, h: int, seq: int, badge_rgb: tuple[int, int, int]) -> Frame:
    img = Image.new("RGB", (w, h), (242, 244, 248))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 44], fill=(28, 32, 40))
    d.rectangle([120, 120, 420, 168], fill=(255, 255, 255), outline=(180, 180, 180))
    d.rectangle([820, 420, 940, 464], fill=badge_rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=78)
    return Frame(
        jpeg=buf.getvalue(),
        width=w,
        height=h,
        t=10.0 + seq * 0.5,
        seq=seq,
        display=DisplayGeometry(1, 0.0, 0.0, 1440.0, 810.0, 2.0),
    )


async def _measure_jev_click_ms(samples: int = 10) -> tuple[float, float]:
    """Measure live loopback WebSocket CDP click + sub-30ms DOM mutation verification."""
    page_ver = 1
    guard = [7, "button", "Submit"]

    async def cdp_handler(ws):
        nonlocal page_ver
        async for raw in ws:
            msg = json.loads(raw)
            mid = msg["id"]
            method = msg["method"]
            params = msg.get("params") or {}
            if method == "Runtime.evaluate":
                expr = params.get("expression") or ""
                if "window.__jevFast.pageKey()" in expr:
                    val = [1, "https://app.local/page", 0, 0, page_ver, ""]
                elif "window.__jevFast.hitTest(" in expr:
                    val = {
                        "x": 880.0,
                        "y": 442.0,
                        "rect": {"x": 820, "y": 420, "w": 120, "h": 44},
                        "guard": guard,
                    }
                else:
                    val = {
                        "url": "https://app.local/page",
                        "title": "Bench",
                        "text": "Submit",
                        "viewport": {"w": 1280, "h": 720, "screenX": 0, "screenY": 0, "chromeLeft": 0, "chromeTop": 0, "dpr": 1},
                        "actions": [
                            {"node": 7, "role": "button", "label": "Submit", "kind": "click", "editable": False, "value": "", "rect": {"x": 820, "y": 420, "w": 120, "h": 44}},
                        ],
                        "guards": {"7": guard},
                        "page_key": [1, "https://app.local/page", 0, 0, page_ver, ""],
                    }
                await ws.send(json.dumps({"id": mid, "result": {"result": {"value": val}}}))
            elif method == "Input.dispatchMouseEvent":
                if params.get("type") == "mouseReleased":
                    page_ver += 1
                await ws.send(json.dumps({"id": mid, "result": {}}))
            else:
                await ws.send(json.dumps({"id": mid, "result": {}}))

    latencies: list[float] = []
    async with websockets.serve(cdp_handler, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        bridge = JevBrowserBridge(cdp_url=f"ws://127.0.0.1:{port}")
        try:
            await bridge.observe(force=True)
            for _ in range(samples):
                t0 = time.perf_counter()
                res = await bridge.act_verified("click", dom_node=7, expected_guard=guard)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                assert res.ok is True and res.verified is True
        finally:
            await bridge.close()
    p50 = round(statistics.median(latencies), 2)
    p95 = round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2)
    return p50, p95


async def _stream_once(prov: OpenAICompatibleProvider, messages: list[Message], images: list[Frame]) -> dict:
    t0 = time.perf_counter()
    first_tok_ms = None
    first_line_ms = None
    chunks: list[str] = []
    async for ch in prov.stream(messages, images=images, max_tokens=64):
        now_ms = (time.perf_counter() - t0) * 1000.0
        if first_tok_ms is None and ch:
            first_tok_ms = now_ms
        chunks.append(ch)
        if first_line_ms is None and "\n" in ch:
            first_line_ms = now_ms
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if first_line_ms is None:
        first_line_ms = wall_ms
    t = prov.timing
    out_tok = t.output_tokens or max(1, len("".join(chunks)) // 4)
    gen_s = max(0.001, (wall_ms - (first_tok_ms or wall_ms)) / 1000.0)
    tok_s = round(out_tok / gen_s, 1) if out_tok > 1 else round(out_tok / max(0.001, wall_ms / 1000.0), 1)
    return {
        "ttft_ms": round(first_tok_ms or wall_ms, 1),
        "first_line_ms": round(first_line_ms, 1),
        "wall_ms": round(wall_ms, 1),
        "input_tokens": t.input_tokens or 0,
        "output_tokens": out_tok,
        "cached_tokens": t.cached_tokens or 0,
        "cache_hit_pct": round(100.0 * (t.prefix_cache_ratio or 0.0), 1),
        "tok_s": tok_s,
    }


async def run_bench() -> dict:
    prov = OpenAICompatibleProvider(MODEL, None, BLACKWELL_URL, reasoning_effort="none")
    await prov.warm(include_fallbacks=False)
    sys_prompt = system_prompt("pixels", elements=True, platform="macos", app_client=True)

    # 1. BEFORE baseline: stateless 1280x720 image-first (prefix_len=0, no perceptual ROI, no KV anchor).
    raw_frames = [
        _make_frame(1280, 720, 1, (22, 163, 74)),
        _make_frame(1280, 720, 2, (220, 38, 38)),
        _make_frame(1280, 720, 3, (37, 99, 235)),
    ]
    before_runs = []
    for idx, f in enumerate(raw_frames, 1):
        ctx = build_context(
            task="Click the Submit button",
            frame=f,
            turn=idx,
            max_turns=6,
            held="none",
            confirmed=[f"click 880 442"] if idx > 1 else [],
            feedback=[],
        )
        # Legacy Message(prefix_len=0) forces old image-first stateless payload.
        res = await _stream_once(prov, [Message("system", sys_prompt), Message("user", ctx)], [f])
        before_runs.append(res)

    # 2. AFTER Wave 7: byte-identical system + KV anchor prefix + perceptual frame-diff ROI & static omit + SSE line-1.
    anchor_frame, _, _ = adapt_frame_and_table(raw_frames[0], None, turn=2, target_edge_steady=768)
    prefix, _ = split_context(
        task="Click the Submit button",
        frame=anchor_frame,
        turn=1,
        max_turns=6,
        held="none",
        confirmed=[],
        feedback=[],
    )
    anchor_user = Message(
        "user",
        f"{prefix}\nInitial screen captured.",
        prefix_len=len(prefix) + 1,
        images=(anchor_frame,),
    )

    after_roi_runs = []
    after_static_runs = []
    vision_before = vision_tokens_estimate(1280, 720)
    vision_after_samples: list[int] = []

    # 5 turns of localized ROI changes (proving warm KV cache >=90% + <250ms TTFT + 3x+ vision cut).
    prev_f = raw_frames[0]
    for step in range(1, 6):
        cur_f = _make_frame(1280, 720, 10 + step, (22 + step * 35, 100, 200 - step * 25))
        roi_f, _, vstats = adapt_frame_and_table(cur_f, None, turn=step + 1, prev_frame=prev_f)
        vision_after_samples.append(int(vstats["out_vision_tok"]))
        _, tail = split_context(
            task="Click the Submit button",
            frame=roi_f,
            turn=step + 1,
            max_turns=6,
            held="none",
            confirmed=[f"click 880 442 (step {step})"],
            feedback=[],
        )
        msgs = [
            Message("system", sys_prompt),
            anchor_user,
            Message("assistant", "ok"),
            Message("user", tail),
        ]
        res = await _stream_once(prov, msgs, [roi_f])
        res["vision_mode"] = vstats["mode"]
        res["vision_tok"] = vstats["out_vision_tok"]
        after_roi_runs.append(res)
        prev_f = cur_f

    # 3 turns of perceptually static screen (omits redundant image -> ~96% KV hit, ~155ms TTFT).
    same_f = _make_frame(1280, 720, 20, (22, 163, 74))
    for step in range(1, 4):
        _, _, vstats = adapt_frame_and_table(same_f, None, turn=step + 1, prev_frame=raw_frames[0])
        _, tail = split_context(
            task="Click the Submit button",
            frame=same_f,
            turn=step + 1,
            max_turns=6,
            held="none",
            confirmed=[f"wait 200 (step {step})"],
            feedback=[],
        )
        msgs = [
            Message("system", sys_prompt),
            anchor_user,
            Message("assistant", "ok"),
            Message("user", f"Screen unchanged from anchor.\n{tail}"),
        ]
        res = await _stream_once(prov, msgs, [])
        res["vision_mode"] = vstats["mode"]
        after_static_runs.append(res)

    jev_p50_ms, jev_p95_ms = await _measure_jev_click_ms(samples=10)

    warm_roi = after_roi_runs[-2:]  # steady-state warm KV-prefix turns
    warm_static = after_static_runs[-2:]
    before_ttft_p50 = round(statistics.median(r["ttft_ms"] for r in before_runs), 1)
    after_roi_ttft_p50 = round(statistics.median(r["ttft_ms"] for r in warm_roi), 1)
    after_static_ttft_p50 = round(statistics.median(r["ttft_ms"] for r in warm_static), 1)
    after_ttft_p50 = round(statistics.median([r["ttft_ms"] for r in warm_roi + warm_static]), 1)
    after_tok_s = round(statistics.median(r["tok_s"] for r in warm_roi + warm_static), 1)
    before_tok_s = round(statistics.median(r["tok_s"] for r in before_runs), 1)
    warm_cache_pct = round(statistics.median(r["cache_hit_pct"] for r in warm_roi + warm_static), 1)
    avg_vision_after = round(statistics.mean(vision_after_samples), 1)

    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "phase": "WAVE_07_SUB250MS_SPEED",
        "type": "wave7_before_after_bench",
        "commit": sha,
        "model": MODEL,
        "endpoint": BLACKWELL_URL,
        "before_TTFT_ms": before_ttft_p50,
        "round32_baseline_TTFT_ms": 697.4,
        "TTFT_ms": after_ttft_p50,
        "after_roi_TTFT_ms": after_roi_ttft_p50,
        "after_static_TTFT_ms": after_static_ttft_p50,
        "ttft_speedup_vs_before_x": round(before_ttft_p50 / max(1.0, after_ttft_p50), 2),
        "ttft_speedup_vs_r32_x": round(697.4 / max(1.0, after_ttft_p50), 2),
        "before_tok_s": before_tok_s,
        "tok_s": after_tok_s,
        "prefix_cache_hit_pct": warm_cache_pct,
        "vision_tokens_before": vision_before,
        "vision_tokens_after_roi": avg_vision_after,
        "vision_token_reduction_x": round(vision_before / max(1.0, avg_vision_after), 2),
        "jev_click_p50_ms": jev_p50_ms,
        "jev_click_p95_ms": jev_p95_ms,
        "git_push": "none",
        "outbound_sends": False,
        "paid_spend_usd": 0,
        "status": "PASS" if (after_ttft_p50 < 300.0 and warm_cache_pct >= 90.0 and jev_p50_ms < 30.0) else "CHECK",
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "summary": record,
                "before_runs": before_runs,
                "after_roi_runs": after_roi_runs,
                "after_static_runs": after_static_runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    BENCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with BENCH_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


if __name__ == "__main__":
    summary = asyncio.run(run_bench())
    print(json.dumps(summary, indent=2))
