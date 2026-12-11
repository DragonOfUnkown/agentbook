"""Contracts of RunnableParallel and RunnablePassthrough that the book's pipelines rely on."""

from __future__ import annotations

import time
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig, RunnableLambda, RunnableParallel, RunnablePassthrough

from examples.ch03_parallel import fan_out, slow  # branches of 0.3, 0.1 and 0.2 seconds


def wall(call: Any) -> float:
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def test_branches_overlap_in_time() -> None:
    assert wall(lambda: fan_out.invoke({"q": "x"})) < 0.45  # sequential would be 0.6


def test_max_concurrency_one_runs_branches_one_at_a_time() -> None:
    assert wall(lambda: fan_out.invoke({"q": "x"}, {"max_concurrency": 1})) >= 0.55


async def test_async_branches_overlap_without_threads() -> None:
    start = time.perf_counter()
    await fan_out.ainvoke({"q": "x"})
    assert time.perf_counter() - start < 0.45


def test_stream_emits_one_key_per_chunk_in_completion_order() -> None:
    assert [next(iter(chunk)) for chunk in fan_out.stream({"q": "x"})] == ["b", "c", "a"]


def test_assign_keeps_input_keys_and_pick_narrows() -> None:
    chain = RunnablePassthrough.assign(n=lambda x: len(x["q"])).pick(["n"])
    assert chain.invoke({"q": "four", "other": 1}) == {"n": 4}


def test_one_failing_branch_fails_the_whole_step() -> None:
    def boom(_: Any) -> None:
        raise ValueError("branch failed")

    with pytest.raises(ValueError, match="branch failed"):
        RunnableParallel(ok=slow("ok", 0.01), bad=RunnableLambda(boom)).invoke({"q": "x"})


def test_config_reaches_every_branch() -> None:
    def tenant(_: Any, config: RunnableConfig) -> str:
        return config["metadata"]["tenant"]

    both = RunnableParallel(x=RunnableLambda(tenant), y=RunnableLambda(tenant))
    assert both.invoke({}, {"metadata": {"tenant": "acme"}}) == {"x": "acme", "y": "acme"}
