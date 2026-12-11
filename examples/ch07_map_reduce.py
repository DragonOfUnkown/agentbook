"""Section 7.3: map-reduce with Send. One worker per topic, all in one superstep, merged by a reducer."""

from __future__ import annotations

import operator
import os
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.rag import locator

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
corpus = BM25Retriever(docs=list(chunk_documents(iter_documents([DATA]))), k=1)


class Brief(TypedDict):
    question: str
    topics: list[str]
    findings: Annotated[list[str], operator.add]  # every worker appends; order is not guaranteed
    summary: str


class TopicTask(TypedDict):  # a worker's private input: it never sees the whole Brief
    topic: str


def plan(state: Brief) -> dict[str, Any]:
    return {"topics": ["paging policy", "release windows", "rollbacks", "data retention"]}


def fan_out(state: Brief) -> list[Send]:
    return [Send("research", {"topic": topic}) for topic in state["topics"]]


def research(task: TopicTask) -> dict[str, Any]:
    time.sleep(0.2)  # stands in for a model call; the four workers overlap
    (hit,) = corpus.invoke(task["topic"])
    return {"findings": [f"{task['topic']}: {locator(hit).split(' > ')[-1]}"]}


def reduce(state: Brief) -> dict[str, Any]:
    return {"summary": "; ".join(sorted(state["findings"]))}  # sort: make the merge deterministic


builder = StateGraph(Brief)
builder.add_node("plan", plan)
builder.add_node("research", research)
builder.add_node("reduce", reduce)
builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", fan_out, ["research"])
builder.add_edge("research", "reduce")
builder.add_edge("reduce", END)
brief = builder.compile(name="map_reduce")

if __name__ == "__main__":
    start = time.perf_counter()
    steps = [e["step"] for e in brief.stream({"question": "Summarize the on-call rules", "topics": [],
                                              "findings": [], "summary": ""}, stream_mode="debug")
             if e["type"] == "task" and e["payload"]["name"] == "research"]
    print(f"{len(steps)} research tasks, supersteps {sorted(set(steps))}, {time.perf_counter() - start:.2f}s")
    print(brief.invoke({"question": "", "topics": [], "findings": [], "summary": ""})["summary"])
