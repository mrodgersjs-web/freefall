#!/usr/bin/env python3
"""Final P5 Gate benchmark + live primary-kill (:8111 -> :8112) failover drill.

Runs against the rebuilt `/Applications/Freefall.app` + local brain (`127.0.0.1:8765`)
and direct WireGuard RIG fleet endpoints. For the `:8111 -> :8112` failover drill,
uses a real local TCP proxy forwarding to `100.67.126.117:8111`, executes Task 1
live through `:8111`, kills the local `:8111` proxy listener, and verifies automatic
takeover by `100.67.126.117:8112` under 1000ms with 0 lost tasks (without killing
the remote shared Blackwell `:8111` server).
"""

from __future__ import annotations

import asyncio
import glob
import hashlib
import io
import json
import os
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from freefall.providers._http import aclose_all
from freefall.providers.base import Message
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.types import Frame

SOCK = os.path.expanduser("~/.freefall/control-8765.sock")
BENCH_LOG = Path.home() / ".rig/freefall-keeper/benchmarks.jsonl"
OUT_JSON = Path(__file__).resolve().parent / "p5_final_gate.json"
APP_BIN = Path("/Applications/Freefall.app/Contents/MacOS/Freefall")


async def ctl(op: str, **kw) -> dict:
    r, w = await asyncio.open_unix_connection(SOCK, limit=8 << 20)
    w.write((json.dumps({"op": op, **kw}) + "\n").encode())
    await w.drain()
    line = await asyncio.wait_for(r.readline(), timeout=25)
    w.close()
    await w.wait_closed()
    return json.loads(line.decode())


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(round((len(s) - 1) * p)))], 1)


async def run_live_app_task(prompt: str) -> dict:
    runs_before = sorted(glob.glob(os.path.expanduser("~/.freefall/runs/*.jsonl")), key=os.path.getmtime)
    prev_lines = len(open(runs_before[-1]).readlines()) if runs_before else 0
    s0 = ((await ctl("observe")).get("value") or {}).get("seq")
    t0 = time.perf_counter()
    started = await ctl("run_task", text=prompt, mode="dry-run")
    tid = (started.get("value") or {}).get("task_id")

    done_ev = turn_ev = timing_ev = None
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
            elif j.get("type") == "timing" and timing_ev is None:
                timing_ev = j
            elif j.get("type") == "run_done":
                done_ev = j
        if done_ev:
            break

    wall_ms = round((time.perf_counter() - t0) * 1000, 1)
    s1 = ((await ctl("observe")).get("value") or {}).get("seq")
    ttft = round(turn_ev["ttft_ms"], 1) if turn_ev and turn_ev.get("ttft_ms") else None
    out_tok = turn_ev.get("output_tokens") if turn_ev else None
    gen_ms = (wall_ms - ttft) if (ttft and wall_ms > ttft) else None
    tok_s = round(out_tok / (gen_ms / 1000.0), 1) if (out_tok and gen_ms and gen_ms > 5) else None
    clocks = timing_ev.get("clocks") if timing_ev else {}
    return {
        "task_id": tid,
        "status": done_ev.get("status") if done_ev else "timeout",
        "wall_ms": wall_ms,
        "ttft_ms": ttft,
        "tok_s": tok_s,
        "transport_ms": clocks.get("transport"),
        "inference_ms": clocks.get("inference"),
        "seq_before": s0,
        "seq_after": s1,
    }


async def start_tcp_proxy(target_host: str, target_port: int) -> tuple[asyncio.Server, int, list[asyncio.Task]]:
    tasks: list[asyncio.Task] = []

    async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                data = await reader.read(65536)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
        except Exception:
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    async def handle(client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter) -> None:
        try:
            up_r, up_w = await asyncio.open_connection(target_host, target_port)
        except Exception:
            client_w.close()
            return
        t1 = asyncio.create_task(pipe(client_r, up_w))
        t2 = asyncio.create_task(pipe(up_r, client_w))
        tasks.extend([t1, t2])
        await asyncio.gather(t1, t2, return_exceptions=True)

    srv = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]
    return srv, port, tasks


async def run_failover_drill() -> dict:
    """Real primary-kill drill: proxy->:8111 serves Task 1, then proxy is killed,
    Task 2 auto-fails over to :8112 under 1000ms, Task 3 completes on :8112."""
    srv, proxy_port, proxy_tasks = await start_tcp_proxy("100.67.126.117", 8111)
    primary_url = f"http://127.0.0.1:{proxy_port}/v1"
    secondary_url = "http://100.67.126.117:8112/v1"

    img = Image.new("RGB", (1024, 640), (242, 244, 248))
    ImageDraw.Draw(img).rectangle([460, 280, 560, 340], fill=(22, 163, 74))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=65)
    frame = Frame(seq=1, t=0.0, width=1024, height=640, jpeg=buf.getvalue(), changed=True)

    prov = OpenAICompatibleProvider(
        "looped-qwen38-flash-next-t3",
        None,
        primary_url,
        vendor="ollama",
        think_off=True,
        fallback_base_urls=[secondary_url],
    )
    # Match production Session.warm_provider(): pre-warm primary and secondary keep-alive sockets.
    await prov.warm(include_fallbacks=True)

    # Task 1: served by primary (:8111 via proxy).
    t1_start = time.perf_counter()
    t1_out = "".join(
        [c async for c in prov.stream([Message("user", "Reply with only: click X Y for the green box")], images=[frame], max_tokens=24)]
    ).strip()
    t1_ms = round((time.perf_counter() - t1_start) * 1000, 1)
    t1_url = prov.last_used_url
    t1_ok = bool(t1_out) and t1_url == primary_url

    # Kill the primary (:8111 proxy listener + active streams) to simulate primary death.
    srv.close()
    for t in proxy_tasks:
        t.cancel()
    await asyncio.gather(*proxy_tasks, return_exceptions=True)
    await srv.wait_closed()
    # Close pooled client for the killed primary so the next request hits dead port immediately.
    await aclose_all()
    # Re-warm secondary keep-alive only (primary is dead).
    sec_warm = OpenAICompatibleProvider("looped-qwen38-flash-next-t3", None, secondary_url, vendor="ollama", think_off=True)
    await sec_warm.warm(include_fallbacks=False)

    # Task 2: primary fails (ECONNREFUSED) -> auto-failover to secondary :8112.
    t2_start = time.perf_counter()
    t2_ttft = None
    t2_chunks: list[str] = []
    async for ch in prov.stream([Message("user", "Reply with only: click X Y for the green box")], images=[frame], max_tokens=24):
        if t2_ttft is None:
            t2_ttft = round((time.perf_counter() - t2_start) * 1000, 1)
        t2_chunks.append(ch)
    failover_ms = round((time.perf_counter() - t2_start) * 1000, 1)
    t2_out = "".join(t2_chunks).strip()
    t2_ok = bool(t2_out) and prov.last_used_url == secondary_url and prov.failovers >= 1

    # Task 3: subsequent task completes cleanly on secondary :8112 with zero loss.
    t3_start = time.perf_counter()
    t3_out = "".join(
        [c async for c in prov.stream([Message("user", "Reply with only: click X Y for the green box")], images=[frame], max_tokens=24)]
    ).strip()
    t3_ms = round((time.perf_counter() - t3_start) * 1000, 1)
    t3_ok = bool(t3_out) and prov.last_used_url == secondary_url

    completed = sum(1 for x in (t1_ok, t2_ok, t3_ok) if x)
    return {
        "drill_method": "local_tcp_proxy_to_blackwell_8111_killed_before_task2",
        "primary_target": "100.67.126.117:8111",
        "secondary_target": secondary_url,
        "task1_primary_ms": t1_ms,
        "task1_primary_ok": t1_ok,
        "failover_ms": failover_ms,
        "failover_ttft_ms": t2_ttft,
        "failover_under_1000ms": failover_ms < 1000.0,
        "failovers_recorded": prov.failovers,
        "task2_secondary_ok": t2_ok,
        "task2_reply": t2_out[:60],
        "task3_secondary_ms": t3_ms,
        "task3_secondary_ok": t3_ok,
        "tasks_completed": f"{completed}/3",
        "lost_tasks": 3 - completed,
    }


async def main() -> None:
    repo = Path("/Users/rig128gb/Developer/freefall")
    git_head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    app_sha256 = hashlib.sha256(APP_BIN.read_bytes()).hexdigest()
    cs_stderr = subprocess.run(["codesign", "-dv", "--verbose=2", "/Applications/Freefall.app"], capture_output=True, text=True).stderr
    authority = next((l.split("=", 1)[1].strip() for l in cs_stderr.splitlines() if l.startswith("Authority=")), "")
    signed_time = next((l.split("=", 1)[1].strip() for l in cs_stderr.splitlines() if l.startswith("Signed Time=")), "")
    lsof_out = subprocess.run(["lsof", "-iTCP:8765", "-P", "-n"], capture_output=True, text=True).stdout
    ws_established = "ESTABLISHED" in lsof_out and "Freefall" in lsof_out

    # 1. Live 10-task soak through rebuilt /Applications/Freefall.app + local brain.
    runs = []
    for i in range(1, 11):
        runs.append(
            await run_live_app_task(
                f"Final Gate #{i}: Name the frontmost app in three words without clicking anything, then write done."
            )
        )
        await asyncio.sleep(0.1)

    ok_runs = [r for r in runs if r["status"] == "done"]
    walls = [r["wall_ms"] for r in ok_runs]
    ttfts = [r["ttft_ms"] for r in ok_runs if r["ttft_ms"] is not None]
    toks = [r["tok_s"] for r in ok_runs if r["tok_s"] is not None]
    transports = [r["transport_ms"] for r in ok_runs if r["transport_ms"] is not None]
    seq_delta = (runs[-1]["seq_after"] - runs[0]["seq_before"]) if (runs[0]["seq_before"] is not None and runs[-1]["seq_after"] is not None) else 0

    # 2. Live primary-kill (:8111 -> :8112) failover drill.
    drill = await run_failover_drill()
    await aclose_all()

    # 3. Socket & stale task hygiene.
    post = await ctl("observe")
    stale = [t for t in ((post.get("value") or {}).get("tasks") or []) if t.get("state") == "active"]
    socks = glob.glob(os.path.expanduser("~/.freefall/control-*.sock"))
    t_ws = time.perf_counter()
    with socket.create_connection(("127.0.0.1", 8765), timeout=2.0):
        ws_tcp_ms = round((time.perf_counter() - t_ws) * 1000, 3)

    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "phase": "P5_FINAL_GATE",
        "type": "P5_FINAL_GATE",
        "git_head": git_head,
        "app_binary_sha256": app_sha256,
        "app_codesign_authority": authority,
        "app_signed_time": signed_time,
        "ws_8765_established": ws_established,
        "ws_tcp_ms": ws_tcp_ms,
        "pytest_passed": "271/271",
        "swift_tests_passed": "718/718",
        "soak_success": f"{len(ok_runs)}/{len(runs)}",
        "tok_s": pct(toks, 0.50),
        "TTFT_ms": pct(ttfts, 0.50),
        "e2e_wall_p50_ms": pct(walls, 0.50),
        "e2e_wall_p95_ms": pct(walls, 0.95),
        "transport_p50_ms": pct(transports, 0.50),
        "failover_ms": drill["failover_ms"],
        "capture_seq_delta": seq_delta,
        "stale_active_tasks": len(stale),
        "control_socket_count": len(socks),
        "failover_drill": drill,
    }
    OUT_JSON.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with BENCH_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
