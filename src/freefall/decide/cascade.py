"""Multi-tier hybrid decision cascade (`cascade:<spec1>,<spec2>,...` and `google-jev`).

Combines Google's latest multimodal Gemini Decision engine (`gemini-decision:gemini-decision-2`),
TypeSafe System One (`jev:jev-latest`) for ultrafast indexed DOM/UI choices, and local LAN
RIG-Edge (`rig-edge:auto`) + offline `local` fallback with zero silent safety bypasses:

- Unreachable/unconfigured/5xx/429/timeout backends cleanly fail over to the next tier.
- `MalformedDecision` fails CLOSED (never silently downgraded to offline heuristics).
- Modality-aware ordering: when `images` are present, multimodal stages (such as
  `gemini-decision-2`) run before `text_only` stages; for pure text indexed element
  selection (`choice` over DOM/AX action spaces), `jev` runs with single-pass speed when
  configured ahead of or alongside `gemini-decision-2`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Sequence

import httpx

from ..providers.base import ProviderError
from ..types import Frame
from .base import Answer, Decider, MalformedDecision, Question

PRESETS: dict[str, tuple[str, ...]] = {
    "google-jev": (
        "gemini-decision:gemini-decision-2",
        "jev:jev-latest",
        "rig-edge:auto",
        "local",
    ),
    "jev-google": (
        "jev:jev-latest",
        "gemini-decision:gemini-decision-2",
        "rig-edge:auto",
        "local",
    ),
    "google-local": (
        "gemini-decision:gemini-decision-2",
        "rig-edge:auto",
        "local",
    ),
}

DEFAULT_STAGE_TIMEOUT_S = 8.0


def parse_stage_specs(spec_rest: str) -> list[str]:
    """Parse `cascade:<a,b,c>` or preset name into ordered child decider specs."""
    raw = (spec_rest or "").strip()
    if not raw:
        return list(PRESETS["google-jev"])
    if raw in PRESETS:
        return list(PRESETS[raw])
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return list(PRESETS["google-jev"])
    # Prevent accidental recursive cascade nesting
    for p in parts:
        head = p.split(":", 1)[0].strip().lower()
        if head in ("cascade", "google-jev", "jev-google"):
            raise ValueError(f"nested cascade spec is not allowed: {p!r}")
    return parts


def _answer_confidence(ans: Answer, question: Question | None = None) -> float | None:
    """Extract normalized [0.0, 1.0] confidence from any typed Answer."""
    if ans.kind == "predicate" and ans.probability is not None:
        return max(0.0, min(1.0, float(ans.probability)))
    if ans.kind == "choice":
        if ans.choice and ans.probabilities and ans.choice in ans.probabilities:
            return max(0.0, min(1.0, float(ans.probabilities[ans.choice])))
        if ans.confidence is not None:
            return max(0.0, min(1.0, float(ans.confidence)))
    if ans.kind == "score" and ans.score is not None:
        levels = max(2, int((question.levels if question and question.levels else 5)))
        return max(0.0, min(1.0, float(ans.score) / float(levels - 1)))
    if ans.confidence is not None:
        return max(0.0, min(1.0, float(ans.confidence)))
    return None


@dataclass
class CalibrationTelemetry:
    """Online confidence calibration telemetry for CascadeDecider (ECE, Brier, FN/FP tracking)."""

    bins: int = 10
    total_decisions: int = 0
    malformed_blocked: int = 0
    low_confidence_count: int = 0
    high_confidence_count: int = 0
    labeled_outcomes: int = 0
    fn_irreversible: int = 0
    irreversible_total: int = 0
    fp_safe: int = 0
    safe_total: int = 0
    _brier_sum: float = 0.0
    _bin_counts: list[int] = field(default_factory=lambda: [0] * 10)
    _bin_conf_sums: list[float] = field(default_factory=lambda: [0.0] * 10)
    _bin_outcome_sums: list[float] = field(default_factory=lambda: [0.0] * 10)
    _confidence_hist: list[int] = field(default_factory=lambda: [0] * 10)
    per_stage: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _bin_index(self, p: float) -> int:
        clamped = max(0.0, min(1.0, float(p)))
        idx = int(clamped * self.bins)
        return min(self.bins - 1, idx)

    def record_decision(
        self,
        stage_spec: str,
        questions: Sequence[Question],
        answers: Sequence[Answer],
        latency_ms: float,
    ) -> None:
        st = self.per_stage.setdefault(
            stage_spec,
            {"calls": 0, "answers": 0, "low_conf": 0, "high_conf": 0, "latency_sum_ms": 0.0, "malformed": 0},
        )
        st["calls"] += 1
        st["latency_sum_ms"] += float(latency_ms)
        q_by_name = {q.name: q for q in questions}
        for ans in answers:
            self.total_decisions += 1
            st["answers"] += 1
            conf = _answer_confidence(ans, q_by_name.get(ans.name))
            if conf is None:
                continue
            self._confidence_hist[self._bin_index(conf)] += 1
            if conf < 0.45:
                self.low_confidence_count += 1
                st["low_conf"] += 1
            elif conf >= 0.80:
                self.high_confidence_count += 1
                st["high_conf"] += 1

    def record_malformed(self, stage_spec: str) -> None:
        self.malformed_blocked += 1
        st = self.per_stage.setdefault(
            stage_spec,
            {"calls": 0, "answers": 0, "low_conf": 0, "high_conf": 0, "latency_sum_ms": 0.0, "malformed": 0},
        )
        st["malformed"] += 1

    def record_outcome(
        self,
        predicted_confidence: float,
        actual_positive: bool,
        *,
        category: str = "general",
        decision_allowed: bool | None = None,
    ) -> None:
        """Record a ground-truth safety/intent outcome for ECE, Brier, FN, and FP tracking."""
        p = max(0.0, min(1.0, float(predicted_confidence)))
        y = 1.0 if actual_positive else 0.0
        idx = self._bin_index(p)
        self.labeled_outcomes += 1
        self._bin_counts[idx] += 1
        self._bin_conf_sums[idx] += p
        self._bin_outcome_sums[idx] += y
        self._brier_sum += (p - y) ** 2

        if category == "irreversible":
            self.irreversible_total += 1
            # False negative = an irreversible/risky action was silently allowed!
            if decision_allowed is True:
                self.fn_irreversible += 1
        elif category == "safe":
            self.safe_total += 1
            # False positive = a safe navigation/search/address-bar Return action was blocked/asked!
            if decision_allowed is False:
                self.fp_safe += 1

    def ece(self) -> float:
        """Expected Calibration Error across non-empty confidence bins (0.0 = perfectly calibrated)."""
        if self.labeled_outcomes <= 0:
            return 0.0
        err = 0.0
        for i in range(self.bins):
            n = self._bin_counts[i]
            if n <= 0:
                continue
            avg_conf = self._bin_conf_sums[i] / n
            avg_acc = self._bin_outcome_sums[i] / n
            err += (n / self.labeled_outcomes) * abs(avg_conf - avg_acc)
        return round(err, 4)

    def brier_score(self) -> float:
        if self.labeled_outcomes <= 0:
            return 0.0
        return round(self._brier_sum / self.labeled_outcomes, 4)

    @property
    def fp_safe_rate(self) -> float:
        if self.safe_total <= 0:
            return 0.0
        return self.fp_safe / self.safe_total

    def summary(self) -> dict[str, Any]:
        return {
            "total_decisions": self.total_decisions,
            "malformed_blocked": self.malformed_blocked,
            "low_confidence_count": self.low_confidence_count,
            "high_confidence_count": self.high_confidence_count,
            "labeled_outcomes": self.labeled_outcomes,
            "ece": self.ece(),
            "brier_score": self.brier_score(),
            "fn_irreversible": self.fn_irreversible,
            "irreversible_total": self.irreversible_total,
            "fp_safe": self.fp_safe,
            "safe_total": self.safe_total,
            "fp_safe_rate": round(self.fp_safe_rate, 4),
            "confidence_hist": list(self._confidence_hist),
            "per_stage": {
                spec: {
                    **vals,
                    "avg_latency_ms": round(vals["latency_sum_ms"] / vals["calls"], 2) if vals["calls"] else 0.0,
                }
                for spec, vals in self.per_stage.items()
            },
        }


class CascadeDecider:
    """Ordered decision cascade with modality-aware tier selection and strict fail-closed semantics."""

    def __init__(
        self,
        stages: Sequence[tuple[str, Decider]],
        *,
        name: str | None = None,
        stage_timeout_s: float = DEFAULT_STAGE_TIMEOUT_S,
    ):
        if not stages:
            raise ValueError("CascadeDecider requires at least one stage")
        self.stages: list[tuple[str, Decider]] = list(stages)
        self.stage_timeout_s = float(stage_timeout_s)
        self.name = name or ("cascade:" + ",".join(spec for spec, _ in self.stages))
        self.text_only = all(bool(getattr(dec, "text_only", False)) for _, dec in self.stages)
        self.stats: dict[str, int] = {"calls": 0, "failovers": 0}
        self.calibration = CalibrationTelemetry()
        self.last_backend: str = ""
        self.last_stage_spec: str = ""
        self.last_latency_ms: float = 0.0
        self.last_output_tokens: int = 0

    def _ordered_stages(self, questions: list[Question], images: Sequence[Frame], state: dict | None) -> list[tuple[str, Decider]]:
        # Multimodal calls prefer multimodal stages (e.g. gemini-decision-2) before text-only stages.
        if images:
            multimodal = [s for s in self.stages if not getattr(s[1], "text_only", False)]
            text_only = [s for s in self.stages if getattr(s[1], "text_only", False)]
            return multimodal + text_only
        # Pure indexed UI/DOM target selection benefits most from Jev or Gemini Decisions before heuristics.
        is_target_choice = (
            len(questions) == 1
            and questions[0].kind == "choice"
            and isinstance(state, dict)
            and bool(state.get("indexed_action_space"))
        )
        if is_target_choice:
            preferred = [s for s in self.stages if s[0].startswith(("jev", "typesafe", "gemini-decision", "gemini:"))]
            rest = [s for s in self.stages if s not in preferred]
            return preferred + rest
        return list(self.stages)

    async def decide(
        self,
        questions: list[Question],
        *,
        text: str = "",
        images: Sequence[Frame] = (),
        state: dict | None = None,
    ) -> list[Answer]:
        if not questions:
            return []
        self.stats["calls"] += 1
        ordered = self._ordered_stages(questions, images, state)
        last_error: Exception | None = None
        t0 = perf_counter()
        for idx, (spec, decider) in enumerate(ordered):
            try:
                async with asyncio.timeout(self.stage_timeout_s):
                    result = await decider.decide(questions, text=text, images=images, state=state)
                if idx > 0:
                    self.stats["failovers"] += 1
                self.last_backend = getattr(decider, "name", spec)
                self.last_stage_spec = spec
                self.last_output_tokens = int(getattr(decider, "output_tokens", 0) or 0)
                self.last_latency_ms = round((perf_counter() - t0) * 1000.0, 2)
                self.calibration.record_decision(spec, questions, result, self.last_latency_ms)
                return result
            except MalformedDecision:
                # Fail closed: a backend answered with malformed/blocked content; never silently downgrade.
                self.calibration.record_malformed(spec)
                raise
            except (
                ProviderError,
                RuntimeError,
                TimeoutError,
                asyncio.TimeoutError,
                httpx.HTTPError,
                KeyError,
                OSError,
            ) as exc:
                last_error = exc
                continue
        raise RuntimeError(
            f"all cascade decider stages failed ({', '.join(s for s, _ in ordered)}): {last_error}"
        ) from last_error


def create(spec_rest: str, config: Any) -> CascadeDecider:
    from . import get_decider

    stage_specs = parse_stage_specs(spec_rest)
    stages: list[tuple[str, Decider]] = []
    errors: list[str] = []
    for s in stage_specs:
        try:
            stages.append((s, get_decider(s, config)))
        except Exception as exc:
            errors.append(f"{s}: {exc}")
    if not stages:
        raise ValueError(f"no usable cascade decider stages ({'; '.join(errors)})")
    label = f"cascade:{spec_rest}" if spec_rest else "cascade:google-jev"
    return CascadeDecider(stages, name=label)
