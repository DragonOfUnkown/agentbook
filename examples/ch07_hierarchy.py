"""Section 7.5: departments as subgraphs under a top-level supervisor, traced end to end."""

from __future__ import annotations

import operator
import os
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
corpus = BM25Retriever(docs=list(chunk_documents(iter_documents([DATA]))), k=2)


class ResearchDept(TypedDict):  # shares `question` and `notes` with the company state
    question: str
    notes: Annotated[list[str], operator.add]
    queries: list[str]  # private to the department


def research_department():
    def plan(state: ResearchDept) -> dict[str, Any]:
        return {"queries": [state["question"], "postmortem action items"]}

    def search(state: ResearchDept) -> dict[str, Any]:
        return {"notes": [d.page_content.splitlines()[-1] for q in state["queries"] for d in corpus.invoke(q)[:1]]}

    dept = StateGraph(ResearchDept)
    dept.add_node("plan", plan)
    dept.add_node("search", search)
    dept.add_edge(START, "plan")
    dept.add_edge("plan", "search")
    return dept.compile(name="research_dept")


class WritingDept(TypedDict):  # a different schema: it speaks of a brief, not notes
    brief: list[str]
    draft: str


def writing_department():
    def write(state: WritingDept) -> dict[str, Any]:
        return {"draft": " ".join(sorted(set(state["brief"])))}

    dept = StateGraph(WritingDept)
    dept.add_node("write", write)
    dept.add_edge(START, "write")
    return dept.compile(name="writing_dept")


class Company(TypedDict):
    question: str
    notes: Annotated[list[str], operator.add]
    draft: str


research, writing = research_department(), writing_department()


def call_writing(state: Company) -> dict[str, Any]:
    """Different schemas need an adapter node: map in, invoke, map out."""
    return {"draft": writing.invoke({"brief": state["notes"], "draft": ""})["draft"]}


def director(state: Company) -> Literal["research", "writing", "__end__"]:
    if not state["notes"]:
        return "research"
    return "writing" if not state["draft"] else END


builder = StateGraph(Company)
builder.add_node("research", research)  # shared keys: the compiled subgraph is the node
builder.add_node("writing", call_writing)
builder.add_conditional_edges(START, director)
builder.add_conditional_edges("research", director)
builder.add_conditional_edges("writing", director)
company = builder.compile(name="company")

if __name__ == "__main__":
    start: Company = {"question": "SEV2 postmortem deadline", "notes": [], "draft": ""}
    for namespace, update in company.stream(start, stream_mode="updates", subgraphs=True):
        where = " > ".join(ns.split(":")[0] for ns in namespace) or "company"
        print(f"{where:<10} {list(update)}")
    print(company.invoke(start)["draft"])
