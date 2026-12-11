"""A debugging kit for LCEL pipelines (Section 3.4): run trees, timings, failure paths, schemas."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Any

from langchain_core.globals import get_debug, set_debug
from langchain_core.runnables import Runnable
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler
from langchain_core.tracers.schemas import Run


def walk(run: Run, depth: int = 0) -> Iterator[tuple[int, Run]]:
    """Depth-first over a run tree, children in start order."""
    yield depth, run
    for child in sorted(run.child_runs, key=lambda r: r.start_time):
        yield from walk(child, depth + 1)


def duration_ms(run: Run) -> float:
    return (run.end_time - run.start_time).total_seconds() * 1000 if run.end_time else float("nan")


@dataclass(frozen=True)
class Step:
    path: tuple[str, ...]  # names from the root run down to this run
    run_type: str
    ms: float
    error: str | None

    @property
    def name(self) -> str:
        return self.path[-1]


class Recorder(RunCollectorCallbackHandler):
    """Collects complete run trees (the LangSmith run schema) in memory, with no network."""

    def steps(self) -> list[Step]:
        out: list[Step] = []
        for root in self.traced_runs:
            stack: list[str] = []
            for depth, run in walk(root):
                del stack[depth:]
                stack.append(run.name)
                out.append(Step(tuple(stack), run.run_type, duration_ms(run), run.error))
        return out

    def slowest(self, n: int = 5, run_type: str | None = None) -> list[Step]:
        steps = [s for s in self.steps() if len(s.path) > 1 and run_type in (None, s.run_type)]
        return sorted(steps, key=lambda s: s.ms, reverse=True)[:n]

    def root_causes(self) -> list[Step]:
        """Failed runs whose own children all succeeded: where an error started."""
        failed = [s for s in self.steps() if s.error]
        return [s for s in failed if not any(o.path[: len(s.path)] == s.path and o is not s for o in failed)]

    def render(self, *, min_ms: float = 0.0) -> str:
        lines = []
        for step in self.steps():
            if step.ms < min_ms and not step.error:
                continue
            mark = f"  !! {step.error.splitlines()[-1]}" if step.error else ""
            lines.append(f"{'  ' * (len(step.path) - 1)}{step.name} [{step.run_type}] {step.ms:.1f} ms{mark}")
        return "\n".join(lines)


def explain(runnable: Runnable[Any, Any]) -> str:
    """What a pipeline accepts, returns and contains, without running it."""
    schema_in, schema_out = runnable.get_input_jsonschema(), runnable.get_output_jsonschema()
    nodes = [
        node.name
        for node in runnable.get_graph().nodes.values()
        if isinstance(node.data, Runnable)  # the other nodes are input and output schemas
    ]
    return "\n".join([
        f"input:  {schema_in.get('title')} {sorted(schema_in.get('properties', {}))}",
        f"output: {schema_out.get('title')} {sorted(schema_out.get('properties', {}))}",
        f"nodes:  {len(nodes)}: {', '.join(nodes)}",
    ])


@contextlib.contextmanager
def debug_logging(enabled: bool = True) -> Iterator[None]:
    """Turn on LangChain's global debug printing for one block, then restore the old value."""
    previous = get_debug()
    set_debug(enabled)
    try:
        yield
    finally:
        set_debug(previous)


async def event_log(
    runnable: Runnable[Any, Any], inputs: Any, *, include_types: list[str] | None = None
) -> AsyncIterator[str]:
    """`astream_events` reduced to one line per event: kind, run name and a short payload."""
    async for event in runnable.astream_events(inputs, version="v2", include_types=include_types):
        chunk = event["data"].get("chunk")
        payload = getattr(chunk, "content", None) if chunk is not None else ""
        yield f"{event['event']:<22}{event['name']}" + (f"  {payload!r}" if payload else "")
