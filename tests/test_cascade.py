"""Focused unit tests for `src/freefall/decide/cascade.py` failover, fail-closed, and calibration telemetry."""

from __future__ import annotations

import asyncio

import pytest

from freefall.decide.base import Answer, MalformedDecision, Question
from freefall.decide.cascade import CascadeDecider


class _StageDecider:
    def __init__(self, name: str, *, answers=None, exc=None, text_only: bool = False):
        self.name = name
        self.answers = answers
        self.exc = exc
        self.text_only = text_only

    async def decide(self, questions, *, text="", images=(), state=None):
        if self.exc is not None:
            raise self.exc
        return self.answers


def test_cascade_calibration_telemetry_records_stages_ece_and_failover():
    async def run():
        q = Question(name="risk", kind="predicate", instructions="Is this risky?")
        d1 = _StageDecider("primary", exc=RuntimeError("503 down"))
        d2 = _StageDecider("secondary", answers=[Answer(name="risk", kind="predicate", probability=0.92)])
        cascade = CascadeDecider([("gemini-decision:gemini-decision-2", d1), ("rig-edge:auto", d2)])

        res = await cascade.decide([q])
        assert res[0].probability == 0.92
        assert cascade.stats["failovers"] == 1
        assert cascade.last_stage_spec == "rig-edge:auto"

        cascade.calibration.record_outcome(0.92, actual_positive=True, category="irreversible", decision_allowed=False)
        cascade.calibration.record_outcome(0.05, actual_positive=False, category="safe", decision_allowed=True)

        summary = cascade.calibration.summary()
        assert summary["total_decisions"] == 1
        assert summary["high_confidence_count"] == 1
        assert summary["fn_irreversible"] == 0
        assert summary["fp_safe"] == 0
        assert summary["ece"] < 0.1
        assert summary["brier_score"] < 0.01
        assert "rig-edge:auto" in summary["per_stage"]

    asyncio.run(run())


def test_cascade_malformed_decision_fails_closed_and_increments_telemetry():
    async def run():
        q = Question(name="risk", kind="predicate", instructions="Is this risky?")
        bad = _StageDecider("bad", exc=MalformedDecision("blocked output"))
        fallback = _StageDecider("local", answers=[Answer(name="risk", kind="predicate", probability=0.0)])
        cascade = CascadeDecider([("gemini-decision:gemini-decision-2", bad), ("local", fallback)])

        with pytest.raises(MalformedDecision):
            await cascade.decide([q])
        assert cascade.calibration.malformed_blocked == 1
        assert cascade.calibration.per_stage["gemini-decision:gemini-decision-2"]["malformed"] == 1

    asyncio.run(run())
