"""Section 6.7: checkpoints as data. Resume after a crash, read the history, fork the past, use Postgres."""

from __future__ import annotations

import operator
import os
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentbook.memory import sqlite_checkpointer

failures = {"publish": 1}  # publish fails once, like a flaky downstream API


class Job(TypedDict):
    value: int
    steps: Annotated[list[str], operator.add]


def load(state: Job) -> dict[str, Any]:
    return {"value": 10, "steps": ["load"]}


def double(state: Job) -> dict[str, Any]:
    return {"value": state["value"] * 2, "steps": [f"double -> {state['value'] * 2}"]}


def publish(state: Job) -> dict[str, Any]:
    if failures["publish"] > 0:
        failures["publish"] -= 1
        raise ConnectionError("downstream API unavailable")
    return {"steps": [f"publish {state['value']}"]}


def build(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    builder = StateGraph(Job)
    for name, node in [("load", load), ("double", double), ("publish", publish)]:
        builder.add_node(name, node)
    builder.add_edge(START, "load")
    builder.add_edge("load", "double")
    builder.add_edge("double", "publish")
    builder.add_edge("publish", END)
    return builder.compile(checkpointer=checkpointer, name="job")


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "job-1"}}
    with tempfile.TemporaryDirectory() as tmp:
        app = build(sqlite_checkpointer(Path(tmp) / "jobs.sqlite"))
        try:
            app.invoke({"value": 0, "steps": []}, config)
        except ConnectionError as error:
            print("crashed:", error, "| next:", app.get_state(config).next)
        print("resumed:", app.invoke(None, config)["steps"])  # None: continue from the last checkpoint

        print("history, newest first:")
        history = list(app.get_state_history(config))
        for snap in history:
            print(f"  step {snap.metadata['step']:>2}  next={snap.next!s:<14} value={snap.values.get('value')}")

        before_double = next(s for s in history if s.next == ("double",))
        fork = app.update_state(before_double.config, {"value": 50})  # a new branch from the past
        print("fork:", app.invoke(None, fork)["steps"])
        print("thread now has", len(list(app.get_state_history(config))), "checkpoints")

    url = os.environ.get("AGENTBOOK_POSTGRES_URL")
    if url:
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(url) as saver:
            saver.setup()  # creates the checkpoint tables once; safe to repeat
            pg = build(saver)
            thread = {"configurable": {"thread_id": f"pg-{uuid.uuid4().hex[:8]}"}}  # a new thread per run
            print("postgres:", pg.invoke({"value": 0, "steps": []}, thread)["steps"])
    else:
        print("postgres: skipped (set AGENTBOOK_POSTGRES_URL)")
