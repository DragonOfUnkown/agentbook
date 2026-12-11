"""Section 8.4: backoff timing, a breaker opening and recovering, and recovery inside a graph."""

from __future__ import annotations

import asyncio
import operator
import random
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, TimeoutPolicy

from agentbook.resilience import CircuitBreaker, backoff_delays, protected_fallbacks, retry
from agentbook.testing import ScriptedChatModel


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def backoff_demo() -> None:
    rng = random.Random(42).random
    print("full-jitter delays:", [round(d, 2) for d in backoff_delays(attempts=6, base=0.5, cap=8.0, rng=rng)])
    slept: list[float] = []
    failures = iter([ConnectionError("reset"), ConnectionError("reset")])

    @retry(attempts=4, base=0.5, sleep=slept.append, rng=random.Random(1).random)
    def fetch() -> str:
        if (error := next(failures, None)) is not None:
            raise error
        return "200 OK"

    print("fetch ->", fetch(), "after sleeping", [round(s, 2) for s in slept])


class Provider:
    """A provider double that times out until it recovers."""

    def __init__(self) -> None:
        self.up, self.calls = False, 0

    def __call__(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls += 1
        if not self.up:
            raise TimeoutError("provider timed out")
        return AIMessage("primary is back")


def breaker_demo() -> None:
    clock, provider = FakeClock(), Provider()
    backup = ScriptedChatModel(responder=lambda _: AIMessage("answer from the backup provider"))
    breakers = [CircuitBreaker("primary", failure_threshold=3, reset_after=30, clock=clock),
                CircuitBreaker("backup", clock=clock)]
    model = protected_fallbacks([ScriptedChatModel(responder=provider), backup], breakers)
    answers = {model.invoke("hi").text for _ in range(5)}
    print(f"5 requests -> {answers}; primary called {provider.calls} times; breaker {breakers[0].state}")
    clock.now, provider.up = 31.0, True  # after reset_after, the next call is a probe
    print("probe ->", model.invoke("hi").text, "| transitions:",
          " ".join(f"{a}->{b}" for a, b in breakers[0].transitions))


class S(TypedDict):
    question: str
    answer: str
    log: Annotated[list[str], operator.add]


attempts = {"n": 0}


async def call_provider(state: S) -> dict:
    attempts["n"] += 1
    await asyncio.sleep(1.0)  # the provider hangs; the node timeout fires after 0.2 s
    return {"answer": "never"}


def degrade(state: S, error: NodeError) -> Command:
    return Command(update={"answer": "Service is busy; here is the cached answer.",
                           "log": [f"{error.node} failed with {type(error.error).__name__}"]}, goto=END)


async def graph_demo() -> None:
    graph = StateGraph(S)
    graph.add_node("call_provider", call_provider,
                   timeout=TimeoutPolicy(run_timeout=0.2),
                   retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.05, jitter=False,
                                            retry_on=lambda exc: True),
                   error_handler=degrade)
    graph.add_edge(START, "call_provider")
    final = await graph.compile().ainvoke({"question": "q", "answer": "", "log": []})
    print(f"graph: {attempts['n']} attempts -> {final['answer']!r} | {final['log']}")


if __name__ == "__main__":
    backoff_demo()
    breaker_demo()
    asyncio.run(graph_demo())
