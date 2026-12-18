#!/usr/bin/env python3
"""P4 50-step local soak benchmark: baseline vs adaptive ROI/JPEG + sliding-window AX diff.

Runs 100% locally against Mike's WireGuard RIG fleet (Blackwell :8112 + local Freefall brain).
Zero outbound sends, zero paid API spend, zero destructive OS input.
Writes summary JSON to `benchmarks/p4_50step_soak_results.json` and appends a record to
`~/.rig/freefall-keeper/benchmarks.jsonl`.
"""

from __future__ import annotations

import asyncio
import base64
import glob
import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from freefall.brain.context_speed import (
    SlidingContextCompressor,
    adapt_frame_and_table,
    estimate_text_tokens,
    vision_tokens_estimate,
)
from freefall.brain.prompt import build_context, system_prompt
from freefall.config import load_config
from freefall.elements import ElementTable
from freefall.providers import get_provider
from freefall.providers._http import aclose_all
from freefall.providers.base import Message
from freefall.types import DisplayGeometry, Frame

SOCK = os.path.expanduser("~/.freefall/control-8765.sock")
BENCH_LOG = Path.home() / ".rig/freefall-keeper/benchmarks.jsonl"
OUT_JSON = Path(__file__).resolve().parent / "rig" / "p4_50step_soak_results.json"


async def ctl(op: str, **kw) -> dict:
    r, w = await asyncio.open_unix_connection(SOCK, limit=8 << 20)
    w.write((json.dumps({"op": op, **kw}) + "\n").encode())
    await w.drain()
    line = await asyncio.wait_for(r.readline(), timeout=25)
    w.close()
    await w.wait_closed()
    return json.loads(line.decode())


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round((len(s) - 1) * p)))], 1)


def make_ax_table(step: int, width: int, height: int, n_elements: int = 80) -> ElementTable:
    els = {}
    for i in range(1, n_elements + 1):
        # 2 dynamic elements change each step; 78 stay stable as in real desktop workflows.
        is_dyn = i in (1, 2)
        els[i] = {
            "role": "AXTextField" if i == 1 else ("AXButton" if i % 2 else "AXStaticText"),
            "title": f"Step {step} status" if is_dyn else f"Workspace Action {i}",
            "value": f"item-{step}" if i == 1 else None,
            "x": (i * 15) % max(100, width - 120),
            "y": (i * 17) % max(100, height - 60),
            "w": 96,
            "h": 28,
            "enabled": True,
        }
    return ElementTable(table=f"t{step}", frame_seq=step, width=width, height=height, elements=els)


async def call_step(provider, sys_p: str, context: str, frame: Frame) -> dict:
    t0 = time.perf_counter()
    ttft_ms = None
    chunks: list[str] = []
    async for ch in provider.stream(
        [Message("system", sys_p), Message("user", context)],
        images=[frame],
        max_tokens=64,
    ):
        if ttft_ms is None:
            ttft_ms = (time.perf_counter() - t0) * 1000
        chunks.append(ch)
    wall_ms = (time.perf_counter() - t0) * 1000
    in_tok = provider.timing.input_tokens or 0
    out_tok = provider.timing.output_tokens or 0
    gen_ms = max(1.0, wall_ms - (ttft_ms or wall_ms))
    tok_s = round(out_tok / (gen_ms / 1000.0), 1) if out_tok else 0.0
    return {
        "wall_ms": round(wall_ms, 1),
        "ttft_ms": round(ttft_ms or wall_ms, 1),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "tok_s": tok_s,
    }


async def run_desktop_live_check() -> dict:
    runs_before = sorted(glob.glob(os.path.expanduser("~/.freefall/runs/*.jsonl")), key=os.path.getmtime)
    prev_lines = len(open(runs_before[-1]).readlines()) if runs_before else 0
    t0 = time.perf_counter()
    await ctl("run_task", text="Name the frontmost app in three words then write done.", mode="dry-run")
    done_ev = turn_ev = None
    for _ in range(160):
        await asyncio.sleep(0.05)
        runs = sorted(glob.glob(os.path.expanduser("~/.freefall/runs/*.jsonl")), key=os.path.getmtime)
        if not runs:
            continue
        lines = open(runs[-1]).readlines()
        new_lines = lines[prev_lines:] if (runs_before and runs[-1] == runs_before[-1]) else lines
        for raw in new_lines:
            j = json.loads(raw)
            if j.get("type") == "turn_done":
                turn_ev = j
            elif j.get("type") == "run_done":
                done_ev = j
        if done_ev:
            break
    wall_ms = round((time.perf_counter() - t0) * 1000, 1)
    post = await ctl("observe")
    stale = [t for t in ((post.get("value") or {}).get("tasks") or []) if t.get("state") == "active"]
    return {
        "status": done_ev.get("status") if done_ev else "timeout",
        "wall_ms": wall_ms,
        "ttft_ms": round(turn_ev["ttft_ms"], 1) if turn_ev and turn_ev.get("ttft_ms") else None,
        "stale_active_tasks": len(stale),
        "control_socket_count": len(glob.glob(os.path.expanduser("~/.freefall/control-*.sock"))),
    }


async def main() -> None:
    cfg = load_config()
    provider = get_provider(cfg.provider, cfg)
    # Speculatively pre-warm primary + fallback direct-LAN keep-alive pools.
    t_warm = time.perf_counter()
    await provider.warm(include_fallbacks=True)
    warm_ms = round((time.perf_counter() - t_warm) * 1000, 1)

    # Grab one live desktop screenshot from Freefall.app as ground-truth fixture.
    obs = await ctl("observe")
    val = obs.get("value") or {}
    raw_jpeg = base64.b64decode(val["jpeg"])
    w = int(val.get("width") or 1280)
    h = int(val.get("height") or 720)
    disp = DisplayGeometry(display_id=1, x=0.0, y=0.0, width_pt=1440.0, height_pt=810.0, scale=2.0)

    sys_p_ax = system_prompt("pixels", platform="macos", elements=True, app_client=True, draw=False)
    sys_p_noax = system_prompt("pixels", platform="macos", elements=False, app_client=True, draw=False)

    # 1. Baseline 50-step token profile + 10 live sampled Blackwell calls (every 5th step).
    base_vision_toks: list[int] = []
    base_context_toks: list[int] = []
    base_jpeg_bytes: list[int] = []
    base_live: list[dict] = []
    base_confirmed: list[str] = []

    for step in range(1, 51):
        # Realistic 50-step mix: 60% AX-guided turns, 40% localized ROI screen turns.
        has_ax = step % 5 not in (2, 4)
        meta = {} if has_ax else {"changed_rect": [760, 380, 140, 50]}
        fr = Frame(jpeg=raw_jpeg, width=w, height=h, t=float(step), seq=step, display=disp, meta=meta)
        tbl = make_ax_table(step, w, h) if has_ax else None
        ctx = build_context(
            task="Complete 50-step workflow check without modifying files",
            frame=fr,
            turn=step,
            max_turns=50,
            held="none",
            confirmed=base_confirmed,
            feedback=[],
            dry_run=True,
            space="pixels",
            elements=tbl.lines("pixels") if tbl else None,
        )
        base_vision_toks.append(vision_tokens_estimate(fr.width, fr.height))
        base_context_toks.append(estimate_text_tokens(ctx))
        base_jpeg_bytes.append(len(fr.jpeg))
        if step in (1, 5, 10, 15, 20, 25, 30, 35, 40, 50):
            base_live.append(await call_step(provider, sys_p_ax if has_ax else sys_p_noax, ctx, fr))
        base_confirmed.append(f"click {100 + step * 5} {120 + (step % 10) * 10}")

    # 2. P4 Optimized 50-step FULL LIVE SOAK against Blackwell :8112 (all 50 steps executed live!).
    comp = SlidingContextCompressor(keyframe_interval=8, history_window=6)
    opt_vision_toks: list[int] = []
    opt_context_toks: list[int] = []
    opt_jpeg_bytes: list[int] = []
    opt_modes: dict[str, int] = {}
    opt_live: list[dict] = []
    opt_confirmed: list[str] = []

    for step in range(1, 51):
        has_ax = step % 5 not in (2, 4)
        meta = {} if has_ax else {"changed_rect": [760, 380, 140, 50]}
        fr0 = Frame(jpeg=raw_jpeg, width=w, height=h, t=float(step), seq=step, display=disp, meta=meta)
        tbl0 = make_ax_table(step, w, h) if has_ax else None
        fr, tbl, vstats = adapt_frame_and_table(fr0, tbl0, turn=step)
        el_lines, _ = comp.compress_elements(tbl, "pixels", turn=step)
        ctx = build_context(
            task="Complete 50-step workflow check without modifying files",
            frame=fr,
            turn=step,
            max_turns=50,
            held="none",
            confirmed=comp.compress_confirmed(opt_confirmed),
            feedback=[],
            dry_run=True,
            space="pixels",
            elements=el_lines,
        )
        opt_vision_toks.append(vstats["out_vision_tok"])
        opt_context_toks.append(estimate_text_tokens(ctx))
        opt_jpeg_bytes.append(vstats["out_jpeg_bytes"])
        opt_modes[vstats["mode"]] = opt_modes.get(vstats["mode"], 0) + 1
        opt_live.append(await call_step(provider, sys_p_ax if has_ax else sys_p_noax, ctx, fr))
        opt_confirmed.append(f"click {100 + step * 5} {120 + (step % 10) * 10}")

    # 3. Live Freefall.app E2E check after soak.
    app_e2e = await run_desktop_live_check()
    await aclose_all()

    base_v_avg = round(sum(base_vision_toks) / len(base_vision_toks), 1)
    opt_v_avg = round(sum(opt_vision_toks) / len(opt_vision_toks), 1)
    base_c_avg = round(sum(base_context_toks) / len(base_context_toks), 1)
    opt_c_avg = round(sum(opt_context_toks) / len(opt_context_toks), 1)
    base_in_avg = round(sum(r["input_tokens"] for r in base_live) / len(base_live), 1)
    opt_in_avg = round(sum(r["input_tokens"] for r in opt_live) / len(opt_live), 1)
    base_wall_p50 = pct([r["wall_ms"] for r in base_live], 0.50)
    opt_wall_p50 = pct([r["wall_ms"] for r in opt_live], 0.50)
    opt_wall_p95 = pct([r["wall_ms"] for r in opt_live], 0.95)
    opt_ttft_p50 = pct([r["ttft_ms"] for r in opt_live], 0.50)
    base_tok_s_p50 = pct([r["tok_s"] for r in base_live], 0.50)
    opt_tok_s_p50 = pct([r["tok_s"] for r in opt_live], 0.50)
    # Effective step throughput = steps/sec across the 50-step live soak
    base_steps_per_min = round(60000.0 / (sum(r["wall_ms"] for r in base_live) / len(base_live)), 1)
    opt_steps_per_min = round(60000.0 / (sum(r["wall_ms"] for r in opt_live) / len(opt_live)), 1)

    result = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "phase": "P4_CONTEXT_SPEED",
        "type": "p4_50step_context_vision_soak",
        "provider": cfg.provider,
        "speculative_warm_ms": warm_ms,
        "steps_executed_live": len(opt_live),
        "baseline": {
            "vision_tokens_per_step": base_v_avg,
            "context_tokens_per_step": base_c_avg,
            "server_prompt_tokens_per_step": base_in_avg,
            "jpeg_kb_per_step": round(sum(base_jpeg_bytes) / len(base_jpeg_bytes) / 1024, 1),
            "e2e_wall_p50_ms": base_wall_p50,
            "tok_s_p50": base_tok_s_p50,
            "steps_per_min": base_steps_per_min,
        },
        "optimized_p4": {
            "vision_tokens_per_step": opt_v_avg,
            "context_tokens_per_step": opt_c_avg,
            "server_prompt_tokens_per_step": opt_in_avg,
            "jpeg_kb_per_step": round(sum(opt_jpeg_bytes) / len(opt_jpeg_bytes) / 1024, 1),
            "e2e_wall_p50_ms": opt_wall_p50,
            "e2e_wall_p95_ms": opt_wall_p95,
            "ttft_p50_ms": opt_ttft_p50,
            "tok_s_p50": opt_tok_s_p50,
            "steps_per_min": opt_steps_per_min,
            "vision_mode_counts": opt_modes,
        },
        "delta": {
            "vision_tokens_pct": round((opt_v_avg - base_v_avg) / base_v_avg * 100, 1),
            "context_tokens_pct": round((opt_c_avg - base_c_avg) / base_c_avg * 100, 1),
            "server_prompt_tokens_pct": round((opt_in_avg - base_in_avg) / base_in_avg * 100, 1),
            "jpeg_bytes_pct": round((sum(opt_jpeg_bytes) - sum(base_jpeg_bytes)) / sum(base_jpeg_bytes) * 100, 1),
            "e2e_wall_p50_delta_ms": round(opt_wall_p50 - base_wall_p50, 1),
            "tok_s_p50_delta": round(opt_tok_s_p50 - base_tok_s_p50, 1),
            "steps_per_min_delta_pct": round((opt_steps_per_min - base_steps_per_min) / base_steps_per_min * 100, 1),
            "passed_wall_under_1200ms": opt_wall_p50 < 1200.0,
            "passed_vision_reduced": opt_v_avg < base_v_avg,
            "passed_context_reduced": opt_c_avg < base_c_avg,
        },
        "live_app_e2e": app_e2e,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    BENCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    with BENCH_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
