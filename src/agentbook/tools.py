"""Tools that fail well (Section 7.2): validated arguments, idempotent writes, classified errors."""

from __future__ import annotations

import os
import threading
import uuid
from pathlib import Path
from typing import Literal

from langchain.agents.middleware import ToolCallRequest, ToolErrorMiddleware, ToolRetryMiddleware
from langchain.tools import BaseTool, tool
from pydantic import BaseModel, Field

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.rag import locator


class TransientToolError(RuntimeError):
    """A dependency failed in a way that a retry may fix: timeouts, 503s, lock contention."""


def search_tool(sources: list[str | Path], *, k: int = 2) -> BaseTool:
    """Read-only retrieval over a corpus, returned as numbered excerpts with their locations."""
    index = BM25Retriever(docs=list(chunk_documents(iter_documents(sources))), k=k)

    @tool
    def search_docs(query: str) -> str:
        """Search the internal handbook, runbooks and incident reports. Use short keyword queries."""
        hits = index.invoke(query)
        if not hits:
            return "No matching documents. Try different keywords."
        return "\n\n".join(f"[{os.path.basename(str(d.metadata['source']))} | {locator(d)}]\n{d.page_content}"
                           for d in hits)

    return search_docs


class TicketArgs(BaseModel):
    service: Literal["payments", "search", "checkout"] = Field(description="The affected service.")
    severity: Literal["SEV1", "SEV2", "SEV3"] = Field(description="Severity per the handbook.")
    title: str = Field(min_length=10, max_length=120, description="One-line summary of the problem.")
    idempotency_key: str = Field(min_length=8, description="Stable key for this request; reusing it "
                                                          "returns the existing ticket instead of a duplicate.")


class TicketDesk:
    """A stand-in for a ticketing API: idempotent creates, and a configurable number of outages."""

    def __init__(self, failures: int = 0) -> None:
        self.tickets: dict[str, str] = {}
        self.failures = failures
        self._lock = threading.Lock()

    def create(self, args: TicketArgs) -> str:
        with self._lock:
            if args.idempotency_key in self.tickets:  # a retried call: same ticket, no duplicate
                return self.tickets[args.idempotency_key]
            if self.failures > 0:
                self.failures -= 1
                raise TransientToolError("ticket API returned 503")
            ticket = f"INC-{uuid.uuid5(uuid.NAMESPACE_URL, args.idempotency_key).hex[:6].upper()}"
            self.tickets[args.idempotency_key] = ticket
            return ticket


def ticket_tool(desk: TicketDesk) -> BaseTool:
    @tool(args_schema=TicketArgs)
    def create_ticket(service: str, severity: str, title: str, idempotency_key: str) -> str:
        """Open an incident ticket. Search the docs first to pick the severity."""
        ticket = desk.create(TicketArgs(service=service, severity=severity, title=title,
                                        idempotency_key=idempotency_key))
        return f"{ticket} opened for {service} ({severity})"

    return create_ticket


def tool_error_for_model(error: Exception, request: ToolCallRequest) -> str | None:
    """What the model may see when a tool fails. None re-raises: a bug should fail loudly."""
    if isinstance(error, TransientToolError):
        return f"{request.tool_call['name']} is temporarily unavailable. Tell the user and do not retry."
    return None


def resilient_tool_middleware(*, retries: int = 2, initial_delay: float = 0.2) -> list:
    """Order matters: the error handler is outermost, the retry inner, so it sees only final failures."""
    return [
        ToolErrorMiddleware(on_error=tool_error_for_model),
        ToolRetryMiddleware(max_retries=retries, retry_on=(TransientToolError,), on_failure="error",
                            initial_delay=initial_delay, jitter=False),
    ]
