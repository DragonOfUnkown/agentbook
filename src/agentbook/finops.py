"""FinOps (Section 8.5): route by complexity, cache by meaning, and spend tokens on purpose."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import LLMResult

from agentbook.llm import TRANSIENT_ERRORS
from agentbook.resilience import CircuitBreaker

HARD_ASKS = re.compile(r"\b(design|architect\w*|compare|trade-?offs?|why|plan|migrat\w*|debug\w*|optimi[sz]\w*|"
                       r"strateg\w*|prove|root cause)\b", re.IGNORECASE)
CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+|Traceback \(most recent call last\)")


@dataclass(frozen=True)
class Complexity:
    score: float  # 0 = trivial lookup, 1 = needs the frontier model
    reasons: tuple[str, ...]


def complexity(text: str) -> Complexity:
    """Cheap, explainable features. Calibrate the weights on logged traffic, not on intuition."""
    score, reasons = 0.0, []
    if (tokens := math.ceil(len(text) / 4)) > 150:
        score, reasons = score + 0.4, [*reasons, f"long ({tokens} tokens)"]
    if CODE.search(text):
        score, reasons = score + 0.3, [*reasons, "contains code"]
    if asks := sorted({m.lower() for m in HARD_ASKS.findall(text)}):
        score, reasons = score + min(0.5, 0.3 + 0.1 * (len(asks) - 1)), [*reasons, "asks to " + ", ".join(asks)]
    if text.count("?") > 1:
        score, reasons = score + 0.2, [*reasons, "several questions"]
    return Complexity(round(min(score, 1.0), 2), tuple(reasons))


class ComplexityRouter(AgentMiddleware):
    """Model-call middleware. The latest user turn picks the tier ("fast" or "strong") for every call in
    that turn; within a tier, models are tried in order, each behind its breaker when one is given."""

    def __init__(self, tiers: Mapping[str, Sequence[BaseChatModel]], *, threshold: float = 0.5,
                 breakers: Mapping[str, Sequence[CircuitBreaker]] | None = None) -> None:
        super().__init__()
        self.tiers, self.threshold, self.breakers = tiers, threshold, breakers or {}

    def plan(self, request: ModelRequest) -> list[tuple[ModelRequest, CircuitBreaker | None]]:
        last = next((m for m in reversed(request.messages) if m.type == "human"), None)
        tier = "strong" if last is not None and complexity(last.text).score >= self.threshold else "fast"
        models = self.tiers[tier]
        guards = self.breakers.get(tier) or [None] * len(models)
        return [(request.override(model=m), b) for m, b in zip(models, guards, strict=True)]

    def wrap_model_call(self, request: ModelRequest,
                        handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        *first, last = self.plan(request)
        for routed, breaker in first:
            try:
                return breaker.call(handler, routed) if breaker else handler(routed)
            except TRANSIENT_ERRORS:
                continue  # next model in the tier
        routed, breaker = last
        return breaker.call(handler, routed) if breaker else handler(routed)

    async def awrap_model_call(self, request: ModelRequest,
                               handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        *first, last = self.plan(request)
        for routed, breaker in first:
            try:
                return await (breaker.acall(handler, routed) if breaker else handler(routed))
            except TRANSIENT_ERRORS:
                continue
        routed, breaker = last
        return await (breaker.acall(handler, routed) if breaker else handler(routed))


class ContextWindow(AgentMiddleware):
    """Each model call sees the newest turns that fit; the thread's state keeps the full history."""

    def __init__(self, *, window_tokens: int, reserve_output: int) -> None:
        super().__init__()
        self.window_tokens, self.reserve_output = window_tokens, reserve_output

    def fit(self, request: ModelRequest) -> ModelRequest:
        system = [request.system_message] if request.system_message else []
        kept = enforce_window([*system, *request.messages], context_window=self.window_tokens,
                              reserve_output=self.reserve_output)
        return request.override(messages=kept[len(system):])

    def wrap_model_call(self, request: ModelRequest,
                        handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        return handler(self.fit(request))

    async def awrap_model_call(self, request: ModelRequest,
                               handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
        return await handler(self.fit(request))


@dataclass
class _Namespace:
    vectors: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    entries: list[tuple[str, Any, float]] = field(default_factory=list)  # question, value, stored at


class SemanticCache:
    """Answers keyed by meaning. Namespaces keep tenants, prompt versions and corpus versions apart."""

    def __init__(self, embeddings: Embeddings, *, threshold: float, ttl_s: float = 3600.0,
                 max_entries: int = 10_000, clock: Callable[[], float] = time.time) -> None:
        self.embeddings, self.threshold, self.ttl_s = embeddings, threshold, ttl_s
        self.max_entries, self.clock = max_entries, clock
        self.hits = self.misses = 0
        self._spaces: dict[str, _Namespace] = {}
        self._lock = threading.Lock()

    def _unit(self, text: str) -> np.ndarray:
        v = np.asarray(self.embeddings.embed_query(text), dtype=np.float32)
        return v / (np.linalg.norm(v) or 1.0)

    def lookup(self, question: str, *, namespace: str) -> tuple[Any, float, str] | None:
        """(value, similarity, cached question) for the nearest fresh entry above the threshold."""
        query = self._unit(question)
        with self._lock:
            space = self._spaces.get(namespace)
            if space is None or not space.entries:
                self.misses += 1
                return None
            sims = space.vectors @ query
            now = self.clock()
            for i in np.argsort(-sims):
                cached_q, value, stored = space.entries[i]
                if sims[i] < self.threshold:
                    break
                if now - stored <= self.ttl_s:
                    self.hits += 1
                    return value, float(sims[i]), cached_q
            self.misses += 1
            return None

    def store(self, question: str, value: Any, *, namespace: str) -> None:
        vector = self._unit(question)
        with self._lock:
            space = self._spaces.setdefault(namespace, _Namespace(np.empty((0, vector.size), np.float32)))
            space.vectors = np.vstack([space.vectors, vector])[-self.max_entries:]
            space.entries = [*space.entries, (question, value, self.clock())][-self.max_entries:]

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def calibrate(embeddings: Embeddings, pairs: Sequence[tuple[str, str, bool]]) -> list[tuple[float, str, str, bool]]:
    """Similarity of labelled pairs (same answer or not), highest first: pick the threshold above every
    pair labelled False. A false hit serves a wrong answer; a miss only costs money."""
    out = []
    for a, b, same in pairs:
        va, vb = (np.asarray(embeddings.embed_query(t)) for t in (a, b))
        out.append((float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb))), a, b, same))
    return sorted(out, reverse=True)


class BudgetExceeded(RuntimeError):
    pass


class TokenBudget(BaseCallbackHandler):
    """A per-request token budget, checked before each model call and charged after it."""

    raise_error = True  # callback exceptions are swallowed unless the handler asks otherwise

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens, self.used = max_tokens, 0
        self._lock = threading.Lock()

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any) -> None:
        prompt = count_tokens_approximately(messages[0])
        with self._lock:
            if self.used + prompt > self.max_tokens:
                raise BudgetExceeded(f"request budget of {self.max_tokens} tokens: {self.used} used, "
                                     f"next prompt needs about {prompt}")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                with self._lock:
                    self.used += usage.get("total_tokens", 0)


class ContextOverflow(ValueError):
    pass


def enforce_window(messages: Sequence[BaseMessage], *, context_window: int, reserve_output: int,
                   counter: Callable[[Sequence[BaseMessage]], int] = count_tokens_approximately) -> list[BaseMessage]:
    """Drop the oldest turns until prompt + reserved output fit. The system message and the latest
    user turn are never dropped; if they alone do not fit, fail loudly instead of truncating them."""
    budget = context_window - reserve_output
    kept = trim_messages(list(messages), max_tokens=budget, token_counter=counter, strategy="last",
                         start_on="human", include_system=True, allow_partial=False)
    if not kept or kept[-1] is not messages[-1] or counter(kept) > budget:
        raise ContextOverflow(f"the latest turn does not fit in {budget} tokens; summarize or reject it")
    return kept
