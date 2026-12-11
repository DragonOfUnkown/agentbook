"""Section 6.5: an iterative research agent whose loop is bounded by rounds, tokens and a stop rule."""

from __future__ import annotations

import operator
import os
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.testing import ScriptedChatModel

PLAN = ChatPromptTemplate.from_messages([
    ("system", "Reply with the next search query that would help answer the question, or DONE "
               "if the notes already answer it. One line."),
    ("human", "Question: {question}\n\nNotes:\n{notes}"),
])
WRITE = ChatPromptTemplate.from_messages([
    ("system", "Answer the question from the notes only."),
    ("human", "Question: {question}\n\nNotes:\n{notes}"),
])


class Research(TypedDict):
    question: str
    query: str
    notes: Annotated[list[str], operator.add]
    seen: Annotated[list[str], operator.add]  # chunk IDs already read: never pay for them twice
    rounds: int
    tokens: int
    stop_reason: str
    answer: str


def build_researcher(planner: BaseChatModel, writer: BaseChatModel, retriever: BaseRetriever, *,
                     max_rounds: int = 3, token_budget: int = 1_500) -> CompiledStateGraph:
    plan_chain, write_chain = PLAN | planner | StrOutputParser(), WRITE | writer | StrOutputParser()

    def plan(state: Research) -> dict[str, Any]:
        inputs = {"question": state["question"], "notes": "\n".join(state["notes"]) or "none"}
        query = plan_chain.invoke(inputs).strip()
        spent = count_tokens_approximately(PLAN.invoke(inputs).to_messages()) + len(query) // 4
        return {"query": query, "tokens": state["tokens"] + spent,
                "stop_reason": "answered" if query == "DONE" else ""}

    def search(state: Research) -> dict[str, Any]:
        fresh = [d for d in retriever.invoke(state["query"]) if d.id not in state["seen"]][:2]
        spent = sum(len(d.page_content) // 4 for d in fresh)
        rounds, tokens = state["rounds"] + 1, state["tokens"] + spent
        reason = "round limit" if rounds >= max_rounds else "token budget" if tokens >= token_budget else ""
        return {"notes": [d.page_content for d in fresh], "seen": [d.id for d in fresh],
                "rounds": rounds, "tokens": tokens, "stop_reason": reason}

    def write(state: Research) -> dict[str, Any]:
        return {"answer": write_chain.invoke({"question": state["question"], "notes": "\n".join(state["notes"])})}

    builder = StateGraph(Research)
    builder.add_node("plan", plan)
    builder.add_node("search", search)
    builder.add_node("write", write)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", lambda s: "write" if s["stop_reason"] else "search", ["search", "write"])
    builder.add_conditional_edges("search", lambda s: "write" if s["stop_reason"] else "plan", ["plan", "write"])
    builder.add_edge("write", END)
    return builder.compile(name="bounded_researcher")


DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
corpus = BM25Retriever(docs=list(chunk_documents(iter_documents([DATA]))), k=3)
QUESTION = "How long does Northwind keep audit logs and traces?"
START_STATE: Research = {"question": QUESTION, "query": "", "notes": [], "seen": [], "rounds": 0,
                         "tokens": 0, "stop_reason": "", "answer": ""}


def planner() -> ScriptedChatModel:
    return ScriptedChatModel.of("audit log retention", "trace retention days", "DONE")


if __name__ == "__main__":
    writer = ScriptedChatModel(responder=lambda _: "Audit logs: 400 days. Traces: 14 days.")
    for limit in (5, 1):
        final = build_researcher(planner(), writer, corpus, max_rounds=limit).invoke(START_STATE)
        print(f"max_rounds={limit}: rounds={final['rounds']} tokens~{final['tokens']} "
              f"stop={final['stop_reason']!r} notes={len(final['notes'])}")
    print(final["answer"])
