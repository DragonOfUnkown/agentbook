"""Section 6.6: an approval gate that pauses a run for a person, then resumes it, even after a restart."""

from __future__ import annotations

import operator
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from agentbook.memory import sqlite_checkpointer

gate_entries: list[str] = []  # counts how often the gate node starts, to show re-execution


class Change(TypedDict):
    request: str
    action: dict[str, str]
    decision: str
    result: str
    log: Annotated[list[str], operator.add]


def propose(state: Change) -> dict[str, Any]:
    action = {"command": "deploy rollback", "service": "payments", "to": "2026.11.02-3"}
    return {"action": action, "log": [f"proposed {action['command']} {action['service']}"]}


def approve(state: Change) -> dict[str, Any]:
    gate_entries.append(state["request"])  # runs again on resume: keep side effects out of here
    reply = interrupt({"action": state["action"], "question": "Run this action?"})
    if reply["decision"] == "edit":
        return {"action": reply["action"], "decision": "edit", "log": ["reviewer edited the action"]}
    return {"decision": reply["decision"], "log": [f"reviewer chose {reply['decision']}"]}


def route(state: Change) -> Literal["execute", "__end__"]:
    return "execute" if state["decision"] in ("approve", "edit") else END


def execute(state: Change) -> dict[str, Any]:
    a = state["action"]
    return {"result": f"ran: {a['command']} {a['service']} --to {a['to']}", "log": ["executed"]}


def build(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    builder = StateGraph(Change)
    builder.add_node("propose", propose)
    builder.add_node("approve", approve)
    builder.add_node("execute", execute)
    builder.add_edge(START, "propose")
    builder.add_edge("propose", "approve")
    builder.add_conditional_edges("approve", route)
    builder.add_edge("execute", END)
    return builder.compile(checkpointer=checkpointer, name="change_gate")


def thread(name: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": name}}


NEW: Change = {"request": "roll back payments", "action": {}, "decision": "", "result": "", "log": []}

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "gates.sqlite"
        app = build(sqlite_checkpointer(db))
        for name in ("approve-me", "edit-me", "reject-me"):
            paused = app.invoke(NEW, thread(name), version="v2")  # GraphOutput: value + interrupts
            print(f"{name}: paused with {len(paused.interrupts)} interrupt(s)")

        snapshot = app.get_state(thread("approve-me"))
        print("waiting at:", snapshot.next, "| asks:", snapshot.interrupts[0].value["question"])

        restarted = build(sqlite_checkpointer(db))  # the reviewer answers after a deploy
        replies = {
            "approve-me": {"decision": "approve"},
            "edit-me": {"decision": "edit", "action": {"command": "deploy rollback", "service": "payments",
                                                       "to": "2026.11.01-7"}},
            "reject-me": {"decision": "reject"},
        }
        for name, reply in replies.items():
            done = restarted.invoke(Command(resume=reply), thread(name))
            print(f"{name}: {done['result'] or 'nothing executed'} | {done['log']}")
        print("gate node started", len(gate_entries), "times for 3 threads")
