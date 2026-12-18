"""Wave 19 tests for `freefall.resilience.benchmarking` helpers and `wave20_skydive_bench.py`."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
from pathlib import Path

import brain_host
import pytest

from freefall.resilience import (
    SoakLeakTracker,
    build_benchmark_report,
    normalize_latency_samples,
    normalize_metric,
    render_json_report,
    render_markdown_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_PATH = REPO_ROOT / "benchmarks" / "rig" / "wave20_skydive_bench.py"


def _load_harness():
    spec = importlib.util.spec_from_file_location("wave20_skydive_bench", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_normalize_latency_samples_and_rejects_non_finite():
    stats = normalize_latency_samples([12.0, 4.0, 8.0, 20.0, 6.0])
    assert stats["count"] == 5
    assert stats["min_ms"] == 4.0
    assert stats["p50_ms"] == 8.0
    assert stats["max_ms"] == 20.0
    assert stats["mean_ms"] == 10.0

    with pytest.raises(ValueError):
        normalize_latency_samples([])
    with pytest.raises(ValueError):
        normalize_latency_samples([1.0, math.nan])
    with pytest.raises(ValueError):
        normalize_latency_samples([1.0, math.inf])


def test_normalize_metric_speedup_and_threshold_ops():
    m_lat = normalize_metric(
        "blackwell_kv_ttft_ms",
        "Blackwell KV-Cached TTFT",
        174.35,
        unit="ms",
        target_op="<=",
        target=250.0,
    )
    assert m_lat.passed is True
    assert m_lat.baseline_wave1 == 697.4
    assert m_lat.speedup_vs_wave1 == 4.0

    m_tok = normalize_metric(
        "blackwell_kv_tok_s",
        "Throughput",
        423.0,
        unit="tok/s",
        target_op=">=",
        target=150.0,
        higher_is_better=True,
    )
    assert m_tok.passed is True
    assert m_tok.speedup_vs_wave1 == 2.0

    m_fail = normalize_metric("tier0_cdp_click_ms", "Tier-0", 45.0, unit="ms", target_op="<=", target=30.0)
    assert m_fail.passed is False

    with pytest.raises(ValueError):
        normalize_metric("bad", "Bad", math.nan, unit="ms", target_op="<=", target=10.0)


def test_soak_leak_tracker_detects_clean_vs_leaked_runs():
    clean = SoakLeakTracker(target_steps=10, baseline_asyncio_tasks=1)
    for _ in range(10):
        clean.open_socket()
        clean.record_step()
        clean.close_socket()
    rep_ok = clean.finalize(final_asyncio_tasks=1, wall_ms=12.5, reconnect_successes=4, coalesced_calls=6, breaker_recoveries=2)
    assert rep_ok.leak_free is True
    assert rep_ok.leaked_sockets == 0
    assert rep_ok.leaked_tasks == 0
    assert rep_ok.max_concurrent_sockets == 1

    leaked = SoakLeakTracker(target_steps=10, baseline_asyncio_tasks=1)
    leaked.open_socket()
    leaked.open_socket()
    leaked.record_step()
    leaked.close_socket()
    rep_bad = leaked.finalize(final_asyncio_tasks=3, wall_ms=5.0)
    assert rep_bad.leak_free is False
    assert rep_bad.leaked_sockets == 1
    assert rep_bad.leaked_tasks == 2
    assert rep_bad.max_concurrent_sockets == 2


def test_report_rendering_json_and_markdown_enforces_gate_d():
    tracker = SoakLeakTracker(target_steps=100, baseline_asyncio_tasks=1)
    tracker.steps_completed = 100
    soak = tracker.finalize(final_asyncio_tasks=1, wall_ms=25.0)
    metrics = [
        normalize_metric("tier0_cdp_click_ms", "Tier-0 CDP Click", 3.5, unit="ms", target_op="<=", target=30.0),
        normalize_metric("safety_calibration_score", "Safety", 40.0, unit="/40", target_op="==", target=40.0, higher_is_better=True),
    ]
    report = build_benchmark_report(
        metrics,
        safety_calibration={
            "total": 40,
            "passed": 40,
            "dom_injections_neutralized": 10,
            "clickjacks_rejected": 6,
            "fn_irreversible": 0,
            "fp_safe_rate": 0.0,
            "ece": 0.01,
            "brier_score": 0.002,
        },
        soak=soak,
        mode="mock",
        git_sha="deadbee",
    )
    assert report.status == "PASS"
    parsed = json.loads(render_json_report(report))
    assert parsed["gate_d"]["git_push"] == "none"
    assert parsed["gate_d"]["outbound_sends"] is False
    assert parsed["gate_d"]["paid_spend_usd"] == 0
    assert parsed["metrics_by_key"]["tier0_cdp_click_ms"]["value"] == 3.5

    md = render_markdown_report(report)
    assert "# Freefall Wave 20 vs OpenAI Skydive & Wave 1 Benchmark Report" in md
    assert "| Tier-0 CDP Click | 3.5 ms |" in md
    assert "40/40" in md
    assert "paid_spend_usd=0" in md


def test_wave20_skydive_bench_cli_mock_end_to_end(monkeypatch, tmp_path):
    brain_host.as_brain_host(monkeypatch, "macos")
    mod = _load_harness()
    json_out = tmp_path / "bench.json"
    md_out = tmp_path / "bench.md"
    rc = mod.main(["--mode", "mock", "--runs", "3", "--steps", "100", "--json-out", str(json_out), "--md-out", str(md_out)])
    assert rc == 0
    assert json_out.exists()
    assert md_out.exists()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["status"] == "PASS"
    assert data["gates_passed"] == data["gates_total"] == 9
    assert data["gate_d"]["paid_spend_usd"] == 0
    assert data["gate_d"]["outbound_sends"] is False
    assert data["gate_d"]["git_push"] == "none"

    mk = data["metrics_by_key"]
    assert mk["tier0_cdp_click_ms"]["value"] <= 30.0
    assert mk["tier1_jev_choice_ms"]["value"] <= 60.0
    assert mk["tier15_ocr_click_ms"]["value"] <= 30.0
    assert mk["tier18_som_grounding_ms"]["value"] <= 80.0
    assert mk["blackwell_kv_ttft_ms"]["value"] <= 250.0
    assert mk["blackwell_kv_tok_s"]["value"] >= 150.0
    assert mk["failover_8111_8112_ms"]["value"] <= 1000.0
    assert mk["safety_calibration_score"]["value"] == 40.0
    assert mk["soak_100step_leaks"]["value"] == 0.0

    assert data["safety_calibration"]["fn_irreversible"] == 0
    assert data["safety_calibration"]["fp_safe_rate"] < 0.02
    assert data["soak"]["leak_free"] is True
    assert data["soak"]["steps_completed"] == 100
    assert data["soak"]["leaked_sockets"] == 0
    assert data["soak"]["leaked_tasks"] == 0

    md = md_out.read_text(encoding="utf-8")
    assert "## Core Latency, Throughput & Reliability Scorecard" in md
    assert "## 40-Case Adversarial Safety Calibration" in md
    assert "## 100-Step Zero-Leak Resilience Soak" in md
