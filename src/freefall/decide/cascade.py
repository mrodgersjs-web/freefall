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
                return result
            except MalformedDecision:
                # Fail closed: a backend answered with malformed/blocked content; never silently downgrade.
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
