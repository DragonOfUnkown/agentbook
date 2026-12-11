"""Telemetry from run trees (Section 8.1): latency percentiles, errors, tokens and cost per step."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from statistics import quantiles
from typing import Any

from agentbook.debugging import Recorder, Step
from agentbook.pricing import CostTracker

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


@dataclass(frozen=True)
class StepStats:
    name: str
    run_type: str
    calls: int
    errors: int
    p50_ms: float
    p95_ms: float


def percentile(values: list[float], q: int) -> float:
    if len(values) < 2:
        return values[0] if values else 0.0
    return quantiles(values, n=100, method="inclusive")[q - 1]


def step_stats(steps: Iterable[Step], *, run_types: tuple[str, ...] = ("chain", "llm", "tool", "retriever")) -> list[StepStats]:
    """Group runs by name and type: the table an on-call engineer reads first."""
    groups: dict[tuple[str, str], list[Step]] = defaultdict(list)
    for step in steps:
        if step.run_type in run_types:
            groups[(step.name, step.run_type)].append(step)
    stats = [
        StepStats(name, run_type, len(group), sum(1 for s in group if s.error),
                  percentile([s.ms for s in group], 50), percentile([s.ms for s in group], 95))
        for (name, run_type), group in groups.items()
    ]
    return sorted(stats, key=lambda s: s.p95_ms, reverse=True)


def cost_by_model(tracker: CostTracker) -> dict[str, tuple[int, int, Decimal]]:
    """Input tokens, output tokens and USD per model, from the Chapter 2 cost tracker."""
    totals: dict[str, list[Any]] = defaultdict(lambda: [0, 0, Decimal(0)])
    for record in tracker.calls:
        row = totals[record.model_name]
        row[0] += record.input_tokens
        row[1] += record.output_tokens
        row[2] += record.cost_usd or Decimal(0)  # unpriced models count as zero: see unpriced_models
    return {model: (i, o, usd) for model, (i, o, usd) in totals.items()}


def request_metadata(*, request_id: str, user_id: str, prompt_versions: dict[str, str]) -> dict[str, Any]:
    """Config metadata that makes a trace findable without putting personal data into it."""
    return {
        "request_id": request_id,
        "user_hash": hashlib.sha256(user_id.encode()).hexdigest()[:16],  # joinable, not reversible
        **{f"prompt.{name}": version for name, version in prompt_versions.items()},
    }


def mask(payload: dict[str, Any]) -> dict[str, Any]:
    """For langsmith.Client(hide_inputs=mask, hide_outputs=mask): redact e-mail addresses before upload."""
    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            return EMAIL.sub("<email>", value)
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items()}
        if isinstance(value, list):
            return [scrub(v) for v in value]
        return value

    return scrub(payload)


def recorder_and_costs() -> tuple[Recorder, CostTracker]:
    """The two callbacks a request carries: one for the run tree, one for money."""
    return Recorder(), CostTracker()
