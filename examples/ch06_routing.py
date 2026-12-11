"""Section 6.4: typed conditional edges, multipath fan-out, and Command for route-plus-update."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

Topic = Literal["billing", "technical", "general"]
KEYWORDS: dict[Topic, tuple[str, ...]] = {
    "billing": ("invoice", "refund", "charge"),
    "technical": ("error", "timeout", "outage"),
}


class Ticket(TypedDict):
    message: str
    topics: list[Topic]
    replies: Annotated[list[str], operator.add]  # parallel specialists append side by side
    escalated: bool


def classify(state: Ticket) -> dict[str, Any]:
    text = state["message"].lower()
    return {"topics": [t for t, words in KEYWORDS.items() if any(w in text for w in words)]}


def route(state: Ticket) -> list[Topic]:
    """Return several destinations to run them in parallel, or one for a plain branch."""
    return state["topics"] or ["general"]


def billing(state: Ticket) -> dict[str, Any]:
    return {"replies": ["billing: the duplicate charge is refunded"]}


def technical(state: Ticket) -> Command[Literal["escalate", "__end__"]]:
    """A node that decides where to go next and what to write, in one return value."""
    if "outage" in state["message"].lower():
        return Command(goto="escalate", update={"replies": ["technical: this looks like an outage"]})
    return Command(goto=END, update={"replies": ["technical: retry with backoff"]})


def general(state: Ticket) -> dict[str, Any]:
    return {"replies": ["general: a person will follow up"]}


def escalate(state: Ticket) -> dict[str, Any]:
    return {"escalated": True, "replies": ["on-call paged"]}


builder = StateGraph(Ticket)
for name, node in [("classify", classify), ("billing", billing), ("technical", technical),
                   ("general", general), ("escalate", escalate)]:
    builder.add_node(name, node)
builder.add_edge(START, "classify")
builder.add_conditional_edges("classify", route, ["billing", "technical", "general"])
builder.add_edge("billing", END)
builder.add_edge("general", END)
builder.add_edge("escalate", END)
support = builder.compile()

if __name__ == "__main__":
    for message in [
        "I was charged twice, please refund",
        "Checkout outage: every payment times out, and I was charged twice",
        "How do I change my avatar?",
    ]:
        out = support.invoke({"message": message, "topics": [], "replies": [], "escalated": False})
        print(f"{out['topics']!s:<26} escalated={out['escalated']!s:<5} {out['replies']}")
