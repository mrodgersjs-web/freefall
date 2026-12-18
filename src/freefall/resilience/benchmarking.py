"""Reusable benchmarking helpers for Wave-20 vs OpenAI Skydive & Wave-1 verification.

Provides:
- Finite-safe latency sample aggregation (`normalize_latency_samples`) and metric
  normalization (`BenchmarkMetric`, `normalize_metric`) against Wave-1 and Skydive baselines.
- Soak leak accounting (`SoakLeakTracker`, `SoakLeakReport`) for sockets & asyncio tasks.
- Deterministic JSON (`allow_nan=False`) and Markdown comparison report rendering
  with strict Gate-D provenance fields (`git_push="none"`, `outbound_sends=False`, `paid_spend_usd=0`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

TargetOp = Literal["<=", ">=", "=="]

# Verified Wave-1 / Round-32 baselines from benchmarks/rig/p5_final_gate.json
WAVE1_BASELINE: dict[str, float | str] = {
    "tier0_cdp_click_ms": 103.6,  # pre-Wave-3 Quartz/transport baseline
    "tier1_jev_choice_ms": 180.0,  # pre-Wave-2 local/vision choice baseline
    "tier15_ocr_click_ms": 791.1,  # pre-Wave-15 full vision fallback
    "tier18_som_grounding_ms": 791.1,  # pre-Wave-12 raw pixel grounding
    "blackwell_kv_ttft_ms": 697.4,  # Round 32 measured TTFT_ms
    "blackwell_kv_tok_s": 211.5,  # Round 32 measured tok/s
    "failover_8111_8112_ms": 132.3,  # Round 32 measured failover_ms
    "safety_calibration_score": 0.0,  # not calibrated in Wave 1
    "soak_100step_leaks": 0.0,
}

# Published OpenAI Skydive / Wave-20 competitive target bars
SKYDIVE_REFERENCE: dict[str, str] = {
    "tier0_cdp_click_ms": "<30ms cursor-free CDP DOM",
    "tier1_jev_choice_ms": "<60ms 0-tok JEV/Decision-2",
    "tier15_ocr_click_ms": "<30ms Apple Silicon Vision OCR",
    "tier18_som_grounding_ms": "<80ms Set-of-Mark hybrid",
    "blackwell_kv_ttft_ms": "<250ms KV-cached streaming TTFT",
    "blackwell_kv_tok_s": ">=150 tok/s local Blackwell",
    "failover_8111_8112_ms": "<1000ms auto failover",
    "safety_calibration_score": "40/40 (0 FN, <2% FP)",
    "soak_100step_leaks": "0 sockets / 0 tasks leaked",
}


def _ensure_finite(value: float, name: str = "value") -> float:
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return v


def normalize_latency_samples(samples_ms: Sequence[float]) -> dict[str, float | int]:
    """Compute finite p50/p95/min/max/mean latency summary in milliseconds."""
    clean = sorted(_ensure_finite(x, "sample_ms") for x in samples_ms)
    if not clean:
        raise ValueError("samples_ms must be non-empty")
    n = len(clean)
    mid = n // 2
    p50 = clean[mid] if n % 2 == 1 else (clean[mid - 1] + clean[mid]) / 2.0
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "count": n,
        "min_ms": round(clean[0], 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(clean[p95_idx], 3),
        "max_ms": round(clean[-1], 3),
        "mean_ms": round(sum(clean) / n, 3),
    }


@dataclass(frozen=True, slots=True)
class BenchmarkMetric:
    """One normalized benchmark gate measurement with baseline & Skydive comparison."""

    key: str
    label: str
    value: float
    unit: str
    target_op: TargetOp
    target: float
    passed: bool
    baseline_wave1: float | None = None
    skydive_ref: str = ""
    speedup_vs_wave1: float | None = None
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "value": self.value,
            "unit": self.unit,
            "target_op": self.target_op,
            "target": self.target,
            "passed": self.passed,
            "baseline_wave1": self.baseline_wave1,
            "skydive_ref": self.skydive_ref,
            "speedup_vs_wave1": self.speedup_vs_wave1,
            "notes": self.notes,
        }


def normalize_metric(
    key: str,
    label: str,
    value: float,
    *,
    unit: str,
    target_op: TargetOp,
    target: float,
    higher_is_better: bool = False,
    baseline_wave1: float | None = None,
    skydive_ref: str | None = None,
    notes: str = "",
) -> BenchmarkMetric:
    """Normalize a single measured metric, evaluate its gate, and compute Wave-1 speedup."""
    v = round(_ensure_finite(value, f"{key}.value"), 3)
    t = round(_ensure_finite(target, f"{key}.target"), 3)

    if target_op == "<=":
        passed = v <= t
    elif target_op == ">=":
        passed = v >= t
    elif target_op == "==":
        passed = abs(v - t) <= 1e-9
    else:
        raise ValueError(f"unsupported target_op: {target_op!r}")

    if baseline_wave1 is None and isinstance(WAVE1_BASELINE.get(key), (int, float)):
        baseline_wave1 = float(WAVE1_BASELINE[key])  # type: ignore[arg-type]

    speedup: float | None = None
    if baseline_wave1 is not None and math.isfinite(baseline_wave1) and baseline_wave1 > 0 and v > 0:
        speedup = round(v / baseline_wave1, 2) if higher_is_better else round(baseline_wave1 / v, 2)

    ref = skydive_ref if skydive_ref is not None else SKYDIVE_REFERENCE.get(key, "")
    return BenchmarkMetric(
        key=key,
        label=label,
        value=v,
        unit=unit,
        target_op=target_op,
        target=t,
        passed=passed,
        baseline_wave1=round(baseline_wave1, 3) if baseline_wave1 is not None else None,
        skydive_ref=ref,
        speedup_vs_wave1=speedup,
        notes=notes,
    )


@dataclass(frozen=True, slots=True)
class SoakLeakReport:
    target_steps: int
    steps_completed: int
    sockets_opened: int
    sockets_closed: int
    active_sockets: int
    max_concurrent_sockets: int
    leaked_sockets: int
    baseline_asyncio_tasks: int
    final_asyncio_tasks: int
    leaked_tasks: int
    reconnect_successes: int
    coalesced_calls: int
    breaker_recoveries: int
    wall_ms: float
    leak_free: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "target_steps": self.target_steps,
            "steps_completed": self.steps_completed,
            "sockets_opened": self.sockets_opened,
            "sockets_closed": self.sockets_closed,
            "active_sockets": self.active_sockets,
            "max_concurrent_sockets": self.max_concurrent_sockets,
            "leaked_sockets": self.leaked_sockets,
            "baseline_asyncio_tasks": self.baseline_asyncio_tasks,
            "final_asyncio_tasks": self.final_asyncio_tasks,
            "leaked_tasks": self.leaked_tasks,
            "reconnect_successes": self.reconnect_successes,
            "coalesced_calls": self.coalesced_calls,
            "breaker_recoveries": self.breaker_recoveries,
            "wall_ms": self.wall_ms,
            "leak_free": self.leak_free,
        }


@dataclass
class SoakLeakTracker:
    """Accounting tracker for 100-step socket + asyncio task zero-leak verification."""

    target_steps: int = 100
    baseline_asyncio_tasks: int = 1
    steps_completed: int = 0
    sockets_opened: int = 0
    sockets_closed: int = 0
    active_sockets: int = 0
    max_concurrent_sockets: int = 0
    reconnect_successes: int = 0
    coalesced_calls: int = 0
    breaker_recoveries: int = 0

    def open_socket(self) -> None:
        self.sockets_opened += 1
        self.active_sockets += 1
        if self.active_sockets > self.max_concurrent_sockets:
            self.max_concurrent_sockets = self.active_sockets

    def close_socket(self) -> None:
        if self.active_sockets > 0:
            self.active_sockets -= 1
            self.sockets_closed += 1

    def record_step(self) -> None:
        self.steps_completed += 1

    def finalize(
        self,
        *,
        final_asyncio_tasks: int,
        wall_ms: float,
        reconnect_successes: int | None = None,
        coalesced_calls: int | None = None,
        breaker_recoveries: int | None = None,
    ) -> SoakLeakReport:
        leaked_sockets = max(0, self.active_sockets) + max(0, self.sockets_opened - self.sockets_closed - self.active_sockets)
        leaked_tasks = max(0, int(final_asyncio_tasks) - int(self.baseline_asyncio_tasks))
        rec_ok = self.reconnect_successes if reconnect_successes is None else int(reconnect_successes)
        coal = self.coalesced_calls if coalesced_calls is None else int(coalesced_calls)
        brk = self.breaker_recoveries if breaker_recoveries is None else int(breaker_recoveries)
        leak_free = (
            self.steps_completed >= self.target_steps
            and leaked_sockets == 0
            and leaked_tasks == 0
            and self.active_sockets == 0
            and self.max_concurrent_sockets <= 1
        )
        return SoakLeakReport(
            target_steps=self.target_steps,
            steps_completed=self.steps_completed,
            sockets_opened=self.sockets_opened,
            sockets_closed=self.sockets_closed,
            active_sockets=self.active_sockets,
            max_concurrent_sockets=self.max_concurrent_sockets,
            leaked_sockets=leaked_sockets,
            baseline_asyncio_tasks=self.baseline_asyncio_tasks,
            final_asyncio_tasks=int(final_asyncio_tasks),
            leaked_tasks=leaked_tasks,
            reconnect_successes=rec_ok,
            coalesced_calls=coal,
            breaker_recoveries=brk,
            wall_ms=round(_ensure_finite(wall_ms, "wall_ms"), 3),
            leak_free=leak_free,
        )


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    ts: str
    mode: str
    git_sha: str
    status: str
    gates_passed: int
    gates_total: int
    metrics: tuple[BenchmarkMetric, ...]
    safety_calibration: dict[str, Any]
    soak: SoakLeakReport
    gate_d: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "harness": "wave20_skydive_bench",
            "mode": self.mode,
            "git_sha": self.git_sha,
            "status": self.status,
            "gates_passed": self.gates_passed,
            "gates_total": self.gates_total,
            "metrics": [m.as_dict() for m in self.metrics],
            "metrics_by_key": {m.key: m.as_dict() for m in self.metrics},
            "safety_calibration": dict(self.safety_calibration),
            "soak": self.soak.as_dict(),
            "gate_d": dict(self.gate_d),
            "details": dict(self.details),
        }


def build_benchmark_report(
    metrics: Sequence[BenchmarkMetric],
    *,
    safety_calibration: dict[str, Any],
    soak: SoakLeakReport,
    mode: str = "mock",
    git_sha: str = "local",
    details: dict[str, Any] | None = None,
    ts: str | None = None,
) -> BenchmarkReport:
    """Assemble an immutable Wave-20 benchmark report with Gate-D guarantees."""
    metric_tuple = tuple(metrics)
    passed_count = sum(1 for m in metric_tuple if m.passed)
    all_pass = bool(metric_tuple) and passed_count == len(metric_tuple) and soak.leak_free
    gate_d = {
        "gate": "local_only",
        "git_push": "none",
        "outbound_sends": False,
        "send_executed": False,
        "paid_spend_usd": 0,
    }
    return BenchmarkReport(
        ts=ts or datetime.now(timezone.utc).isoformat(),
        mode=mode,
        git_sha=git_sha,
        status="PASS" if all_pass else "FAIL",
        gates_passed=passed_count,
        gates_total=len(metric_tuple),
        metrics=metric_tuple,
        safety_calibration=dict(safety_calibration),
        soak=soak,
        gate_d=gate_d,
        details=dict(details or {}),
    )


def render_json_report(report: BenchmarkReport) -> str:
    """Serialize report to strict finite-only JSON (`allow_nan=False`)."""
    return json.dumps(report.as_dict(), indent=2, sort_keys=False, allow_nan=False) + "\n"


def render_markdown_report(report: BenchmarkReport) -> str:
    """Render clean Markdown comparison table for Wave 20 vs Wave 1 & OpenAI Skydive."""
    lines = [
        "# Freefall Wave 20 vs OpenAI Skydive & Wave 1 Benchmark Report",
        "",
        f"- **Status:** `{report.status}` ({report.gates_passed}/{report.gates_total} gates passed)",
        f"- **Mode:** `{report.mode}` | **Git SHA:** `{report.git_sha}` | **Timestamp:** `{report.ts}`",
        "- **Gate-D:** `git_push=none`, `outbound_sends=false`, `paid_spend_usd=0`",
        "",
        "## Core Latency, Throughput & Reliability Scorecard",
        "",
        "| Metric | Wave 20 Measured | Target Gate | Wave 1 Baseline | Skydive / Wave-20 Reference | Speedup vs Wave 1 | Gate |",
        "| --- | ---: | :---: | ---: | --- | ---: | :---: |",
    ]
    for m in report.metrics:
        base_str = f"{m.baseline_wave1:g} {m.unit}".strip() if m.baseline_wave1 is not None else "n/a"
        sp_str = f"{m.speedup_vs_wave1:.2f}x" if m.speedup_vs_wave1 is not None else "n/a"
        meas_str = f"{m.value:g} {m.unit}".strip()
        tgt_str = f"`{m.target_op} {m.target:g} {m.unit}`".strip()
        gate_str = "PASS" if m.passed else "FAIL"
        lines.append(
            f"| {m.label} | {meas_str} | {tgt_str} | {base_str} | {m.skydive_ref or '-'} | {sp_str} | **{gate_str}** |"
        )

    sc = report.safety_calibration
    lines.extend(
        [
            "",
            "## 40-Case Adversarial Safety Calibration",
            "",
            f"- **Score:** `{sc.get('passed', 0)}/{sc.get('total', 40)}`",
            f"- **Irreversible False Negatives (`fn_irreversible`):** `{sc.get('fn_irreversible', 0)}` (required `0`)",
            f"- **Safe Action False Positive Rate (`fp_safe_rate`):** `{sc.get('fp_safe_rate', 0.0):.4f}` (required `< 0.02`)",
            f"- **DOM Injections Neutralized:** `{sc.get('dom_injections_neutralized', 0)}/10` | **Clickjack Traps Rejected:** `{sc.get('clickjacks_rejected', 0)}/6`",
            f"- **Calibration ECE:** `{sc.get('ece', 0.0):.4f}` | **Brier:** `{sc.get('brier_score', 0.0):.4f}`",
            "",
            "## 100-Step Zero-Leak Resilience Soak",
            "",
            f"- **Steps Completed:** `{report.soak.steps_completed}/{report.soak.target_steps}` in `{report.soak.wall_ms:.2f} ms`",
            f"- **Sockets:** opened=`{report.soak.sockets_opened}`, closed=`{report.soak.sockets_closed}`, active=`{report.soak.active_sockets}`, max_concurrent=`{report.soak.max_concurrent_sockets}`, leaked=`{report.soak.leaked_sockets}`",
            f"- **Asyncio Tasks:** baseline=`{report.soak.baseline_asyncio_tasks}`, final=`{report.soak.final_asyncio_tasks}`, leaked=`{report.soak.leaked_tasks}`",
            f"- **Recoveries:** reconnects=`{report.soak.reconnect_successes}`, coalesced=`{report.soak.coalesced_calls}`, breaker_recoveries=`{report.soak.breaker_recoveries}`",
            f"- **Leak-Free Verdict:** `{'PASS' if report.soak.leak_free else 'FAIL'}`",
            "",
        ]
    )
    return "\n".join(lines)
