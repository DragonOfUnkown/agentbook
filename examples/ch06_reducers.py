"""Section 6.2: what happens when several nodes write the same key."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
from langgraph.errors import InvalidUpdateError
from langgraph.graph import START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Overwrite


def keep_max(current: dict[str, float], update: dict[str, float]) -> dict[str, float]:
    """A custom reducer: merge score maps and keep the highest score per key."""
    return {k: max(v for v in (current.get(k), update.get(k)) if v is not None) for k in current | update}


class Review(TypedDict):
    notes: Annotated[list[str], operator.add]  # concatenated
    scores: Annotated[dict[str, float], keep_max]  # merged by our rule
    verdict: str  # no reducer: at most one write per superstep


def security(state: Review) -> dict[str, Any]:
    return {"notes": ["security: no findings"], "scores": {"risk": 0.2, "quality": 0.7}}


def style(state: Review) -> dict[str, Any]:
    return {"notes": ["style: two nits"], "scores": {"quality": 0.9}}


def decide(state: Review) -> dict[str, Any]:
    return {"verdict": "approve" if state["scores"]["risk"] < 0.5 else "block"}


def build(*, both_write_verdict: bool = False) -> CompiledStateGraph:
    def also(verdict: str) -> dict[str, Any]:
        return {"verdict": verdict} if both_write_verdict else {}

    builder = StateGraph(Review)
    builder.add_node("security", lambda s: {**security(s), **also("approve")})
    builder.add_node("style", lambda s: {**style(s), **also("revise")})
    builder.add_node("decide", decide)
    builder.add_edge(START, "security")
    builder.add_edge(START, "style")  # two edges from START: both run in the same superstep
    builder.add_edge(["security", "style"], "decide")  # a join: waits for both
    return builder.compile()


if __name__ == "__main__":
    empty: Review = {"notes": [], "scores": {}, "verdict": ""}
    print(build().invoke(empty))
    try:
        build(both_write_verdict=True).invoke(empty)
    except InvalidUpdateError as error:
        print("conflict:", str(error).splitlines()[0])

    history = [HumanMessage("Hi", id="h1"), AIMessage("Helo!", id="a1")]
    print([m.text for m in add_messages(history, [AIMessage("Hello!", id="a1")])])  # same ID: replaced
    print([m.text for m in add_messages(history, [RemoveMessage(id="h1")])])  # removed
    print([m.text for m in add_messages(history, [HumanMessage("Next?")])])  # new ID: appended

    reset = StateGraph(Review)
    reset.add_node("reset", lambda s: {"notes": Overwrite(["fresh start"])})  # bypasses the reducer
    reset.add_edge(START, "reset")
    print(reset.compile().invoke({"notes": ["old"], "scores": {}, "verdict": ""})["notes"])
