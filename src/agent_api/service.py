"""The service layer: input hygiene, thread scoping, budgets, telemetry and errors (Section 8.6)."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from fastapi.sse import ServerSentEvent
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, ConfigDict, Field

from agent_api.graph import LIMITED, Status
from agent_api.settings import ApiSettings
from agentbook.finops import BudgetExceeded, ContextOverflow, TokenBudget
from agentbook.guardrails import BLOCKED, OutputPolicy, OutputViolation, Redaction, StreamGuard, redact, sanitize
from agentbook.llm import TRANSIENT_ERRORS
from agentbook.pricing import CostTracker
from agentbook.telemetry import request_metadata

log = logging.getLogger("agent_api")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=20_000)  # the tighter, configurable cap is checked below
    session_id: str = Field(pattern=r"^[A-Za-z0-9_-]{8,64}$")


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: str = "0"  # a string, so no client rounds money through a float


class ChatResponse(BaseModel):
    request_id: str
    session_id: str
    status: Status
    answer: str
    redacted: dict[str, int] = Field(default_factory=dict, description="Kinds of personal data removed")
    usage: Usage


class ServiceError(Exception):
    def __init__(self, status_code: int, code: str, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.status_code, self.code, self.message, self.retry_after = status_code, code, message, retry_after


@dataclass
class Turn:
    """One prepared request: everything is validated before the first byte of the response."""

    request_id: str
    session_id: str
    tenant: str
    inputs: dict[str, Any]
    config: RunnableConfig
    cleaned: Redaction
    costs: CostTracker
    started: float


class AgentService:
    def __init__(self, graph: CompiledStateGraph, settings: ApiSettings, policy: OutputPolicy) -> None:
        self.graph, self.settings, self.policy = graph, settings, policy

    def prepare(self, body: ChatRequest, tenant: str, request_id: str) -> Turn:
        if len(body.message) > self.settings.max_message_chars:
            raise ServiceError(413, "message_too_long",
                               f"Messages are limited to {self.settings.max_message_chars} characters.")
        cleaned = redact(sanitize(body.message, max_chars=self.settings.max_message_chars))
        if not cleaned.text:
            raise ServiceError(422, "empty_message", "The message is empty after cleaning.")
        costs = CostTracker()
        config: RunnableConfig = {
            "configurable": {"thread_id": f"{tenant}:{body.session_id}"},  # tenants never share threads
            "callbacks": [costs, TokenBudget(self.settings.request_token_budget)],
            "metadata": request_metadata(request_id=request_id, user_id=tenant,
                                         prompt_versions={"agent": self.settings.prompt_version}),
            "tags": [f"tenant:{tenant}"],
            "recursion_limit": 4 * self.settings.model_call_limit + 10,
        }
        return Turn(request_id, body.session_id, tenant,
                    {"messages": [HumanMessage(cleaned.text)], "tenant": tenant},
                    config, cleaned, costs, time.perf_counter())

    async def chat(self, turn: Turn) -> ChatResponse:
        try:
            values = await self.graph.ainvoke(turn.inputs, turn.config)
        except (BudgetExceeded, ContextOverflow) as exc:
            return self._finish(turn, "limited", LIMITED, reason=type(exc).__name__)
        except TRANSIENT_ERRORS as exc:
            self._log(turn, "unavailable", reason=type(exc).__name__)
            raise ServiceError(503, "providers_unavailable", "The model providers are unavailable. Retry shortly.",
                               retry_after=30) from exc
        return self._from_state(turn, values)

    async def stream(self, turn: Turn) -> AsyncIterator[ServerSentEvent]:
        """Events: meta, step*, token*, then final or error. A step event names a node that finished.
        The final event is authoritative: a client replaces the streamed text with final.answer."""
        guard, suppressed = StreamGuard(self.policy), False
        yield ServerSentEvent(event="meta", data={"request_id": turn.request_id, "redacted": turn.cleaned.found})
        try:
            async for namespace, mode, chunk in self.graph.astream(
                    turn.inputs, turn.config, stream_mode=["updates", "messages"], subgraphs=True):
                if mode == "updates" and not namespace:
                    for node in chunk:
                        yield ServerSentEvent(event="step", data={"completed": node})
                elif mode == "messages" and len(namespace) == 1 and namespace[0].startswith("agent:"):
                    message, meta = chunk
                    if meta.get("langgraph_node") != "model" or not isinstance(message, AIMessageChunk):
                        continue
                    try:
                        if not suppressed and (text := guard.feed(message.text)):
                            yield ServerSentEvent(event="token", data={"text": text})
                    except OutputViolation:
                        suppressed = True  # keep consuming: the graph's check node rewrites the state
            if not suppressed and (tail := guard.finish()):
                yield ServerSentEvent(event="token", data={"text": tail})
        except OutputViolation:
            pass  # the final event below carries the withheld status
        except (BudgetExceeded, ContextOverflow) as exc:
            yield ServerSentEvent(event="final", data=self._finish(turn, "limited", LIMITED,
                                                                   reason=type(exc).__name__).model_dump())
            return
        except TRANSIENT_ERRORS as exc:
            self._log(turn, "unavailable", reason=type(exc).__name__)
            yield ServerSentEvent(event="error", data={"code": "providers_unavailable", "retry_after": 30})
            return
        state = await self.graph.aget_state(turn.config)
        yield ServerSentEvent(event="final", data=self._from_state(turn, state.values).model_dump())

    def _from_state(self, turn: Turn, values: dict[str, Any]) -> ChatResponse:
        status: Status = values.get("status", "answered")
        answer = BLOCKED if status == "blocked" else values["messages"][-1].text
        return self._finish(turn, status, answer, reason=values.get("reason"))

    def _finish(self, turn: Turn, status: Status, answer: str, *, reason: str | None = None) -> ChatResponse:
        calls = turn.costs.calls
        usage = Usage(input_tokens=sum(c.input_tokens for c in calls),
                      output_tokens=sum(c.output_tokens for c in calls),
                      cost_usd=str(turn.costs.total_usd.quantize(Decimal("0.000001"))))
        self._log(turn, status, reason=reason, usage=usage)
        return ChatResponse(request_id=turn.request_id, session_id=turn.session_id, status=status,
                            answer=answer, redacted=turn.cleaned.found, usage=usage)

    def _log(self, turn: Turn, status: str, *, reason: str | None = None, usage: Usage | None = None) -> None:
        """One JSON line per request: what dashboards and alerts are built from. No message text."""
        log.info(json.dumps({
            "event": "chat", "request_id": turn.request_id, "tenant": turn.tenant, "status": status,
            "reason": reason, "latency_ms": round((time.perf_counter() - turn.started) * 1000, 1),
            "redacted": turn.cleaned.found, **(usage.model_dump() if usage else {}),
            "models": sorted({c.model_name for c in turn.costs.calls}),
        }))
