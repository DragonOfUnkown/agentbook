"""Section 6.1: one cyclic graph, the supersteps it runs in, and the limit that stops a runaway loop."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph


class Draft(TypedDict):
    text: str
    revisions: int
    log: Annotated[list[str], operator.add]  # a reducer: writes are appended, not replaced


def write(state: Draft) -> dict[str, Any]:
    return {"text": "draft v1", "revisions": 0, "log": ["write"]}


def critique(state: Draft) -> dict[str, Any]:
    return {"log": [f"critique v{state['revisions'] + 1}"]}


def revise(state: Draft) -> dict[str, Any]:
    n = state["revisions"] + 1
    return {"text": f"draft v{n + 1}", "revisions": n, "log": [f"revise to v{n + 1}"]}


def good_enough(state: Draft) -> Literal["revise", "__end__"]:
    return "revise" if state["revisions"] < 2 else END


builder = StateGraph(Draft)
builder.add_node("write", write)
builder.add_node("critique", critique)
builder.add_node("revise", revise)
builder.add_edge(START, "write")
builder.add_edge("write", "critique")
builder.add_conditional_edges("critique", good_enough)
builder.add_edge("revise", "critique")  # the back edge: a cycle no DAG can express
graph = builder.compile()

START_STATE: Draft = {"text": "", "revisions": 0, "log": []}

if __name__ == "__main__":
    print("\n".join(line.strip() for line in graph.get_graph().draw_mermaid().splitlines() if "->" in line))
    for event in graph.stream(START_STATE, stream_mode="debug"):
        if event["type"] == "task":
            print(f"superstep {event['step']}: {event['payload']['name']}")
    final = graph.invoke(START_STATE)
    print(final["text"], final["log"])
    try:
        graph.invoke(START_STATE, {"recursion_limit": 4})
    except GraphRecursionError as error:
        print("stopped:", str(error).split(" without")[0])
