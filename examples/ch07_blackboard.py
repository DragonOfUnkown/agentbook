"""Section 7.4: the blackboard pattern. Agents refine shared, versioned entries until all are accepted."""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

FACTS = {"audit logs": "400 days", "traces": "14 days", "application logs": "30 days"}  # the source of truth
FIRST_DRAFTS = {"audit logs": "40 days", "traces": "14 days", "application logs": "30 days"}  # one error


class Entry(BaseModel):
    text: str
    author: str
    version: int
    status: Literal["draft", "challenged", "accepted"]
    note: str = ""


def merge_board(board: dict[str, Entry], updates: dict[str, Entry]) -> dict[str, Entry]:
    """Custom reducer: per section, the higher version wins, so stale writes cannot clobber newer ones."""
    merged = dict(board)
    for section, entry in updates.items():
        if section not in merged or entry.version > merged[section].version:
            merged[section] = entry
    return merged


class Blackboard(TypedDict):
    board: Annotated[dict[str, Entry], merge_board]  # shared fields: everyone reads the latest entry
    log: Annotated[list[str], operator.add]  # message passing: who did what, in order
    rounds: int


def drafter(state: Blackboard) -> dict[str, Any]:
    updates = {}
    for section in FACTS:
        current = state["board"].get(section)
        if current is None:
            updates[section] = Entry(text=f"{section}: {FIRST_DRAFTS[section]}", author="drafter",
                                     version=1, status="draft")
        elif current.status == "challenged":  # fix only what the checker challenged
            updates[section] = Entry(text=f"{section}: {current.note}", author="drafter",
                                     version=current.version + 1, status="draft")
    return {"board": updates, "log": [f"drafter wrote {sorted(updates)}"], "rounds": state["rounds"] + 1}


def checker(state: Blackboard) -> dict[str, Any]:
    updates = {}
    for section, entry in state["board"].items():
        if entry.status != "draft":
            continue
        claimed = re.search(r"\d+ days", entry.text)
        ok = claimed is not None and claimed.group(0) == FACTS[section]
        updates[section] = entry.model_copy(update={
            "version": entry.version + 1, "author": "checker",
            "status": "accepted" if ok else "challenged", "note": "" if ok else FACTS[section],
        })
    verdicts = {s: e.status for s, e in updates.items()}
    return {"board": updates, "log": [f"checker: {verdicts}"]}


def next_step(state: Blackboard) -> Literal["drafter", "__end__"]:
    done = all(e.status == "accepted" for e in state["board"].values())
    return END if done or state["rounds"] >= 3 else "drafter"


builder = StateGraph(Blackboard)
builder.add_node("drafter", drafter)
builder.add_node("checker", checker)
builder.add_edge(START, "drafter")
builder.add_edge("drafter", "checker")
builder.add_conditional_edges("checker", next_step)
board_app = builder.compile(name="blackboard")

if __name__ == "__main__":
    final = board_app.invoke({"board": {}, "log": [], "rounds": 0})
    print("\n".join(final["log"]))
    for section, entry in final["board"].items():
        print(f"{section:<17} v{entry.version} {entry.status:<9} {entry.text}")
    stale = Entry(text="audit logs: 40 days", author="late writer", version=1, status="draft")
    print("stale write ignored:", merge_board(final["board"], {"audit logs": stale})["audit logs"].text)
