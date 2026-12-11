"""Section 6.3: a multi-node workflow with typed input and output, a fan-out, a join and an LCEL node."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.rag import locator
from agentbook.testing import ScriptedChatModel

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
OWNERS = {"payments": "payments-team", "search": "search-team"}
documents = BM25Retriever(docs=list(chunk_documents(iter_documents([DATA]))), k=1)


class Ticket(BaseModel):
    service: str
    severity: str
    owner: str
    reference: str
    summary: str


class TicketIn(TypedDict):
    report: str


class TicketOut(TypedDict):
    ticket: Ticket


class TicketState(TicketIn, TicketOut, total=False):
    service: str
    severity: str
    owner: str
    reference: str
    summary: str


def parse(state: TicketState) -> dict[str, Any]:
    report = state["report"].lower()
    service = next((s for s in OWNERS if s in report), "unknown")
    severity = (m.group(0).upper() if (m := re.search(r"sev[123]", report)) else "SEV3")
    return {"service": service, "severity": severity}


def owner(state: TicketState) -> dict[str, Any]:
    return {"owner": OWNERS.get(state["service"], "platform-team")}


def reference(state: TicketState) -> dict[str, Any]:
    """The most similar indexed document: a runbook section or a past incident."""
    hits = documents.invoke(f"{state['service']} {state['report']}")
    if not hits:
        return {"reference": "none"}
    where = locator(hits[0])
    return {"reference": Path(hits[0].metadata["source"]).name + (f" ({where})" if where else "")}


def summarize_reply(messages: list[BaseMessage]) -> str:
    return "Checkout requests time out; the payments pool looks exhausted."


SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Summarize the incident report for the on-call engineer in one sentence."),
    ("human", "{report}"),
])
# A Runnable is a valid node: it receives the state and must return an update.
draft = (SUMMARY_PROMPT | ScriptedChatModel(responder=summarize_reply) | StrOutputParser()
         | (lambda text: {"summary": text})).with_config(run_name="draft")


def assemble(state: TicketState) -> dict[str, Any]:
    fields = {k: state[k] for k in ("service", "severity", "owner", "reference", "summary")}
    return {"ticket": Ticket(**fields)}


builder = StateGraph(TicketState, input_schema=TicketIn, output_schema=TicketOut)
for name, node in [("parse", parse), ("owner", owner), ("reference", reference), ("draft", draft),
                   ("assemble", assemble)]:
    builder.add_node(name, node)
builder.add_edge(START, "parse")
builder.add_edge("parse", "owner")
builder.add_edge("parse", "reference")  # fan-out: owner and reference run in the same superstep
builder.add_edge(["owner", "reference"], "draft")  # join
builder.add_edge("draft", "assemble")
builder.add_edge("assemble", END)
workflow = builder.compile(name="incident_ticket")

if __name__ == "__main__":
    result = workflow.invoke({"report": "SEV2: payments checkout requests time out after the pool change"})
    print(sorted(result))  # the output schema hides intermediate keys
    print(result["ticket"].model_dump_json(indent=2))
    print([node for node in workflow.get_graph().nodes if not node.startswith("__")])
