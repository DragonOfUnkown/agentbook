"""Per-call token cost accounting (Section 2.2).

Prices are USD per 1M tokens, checked on 2026-12-08 against
https://developers.openai.com/api/docs/pricing and
https://platform.claude.com/docs/en/about-claude/pricing. Re-check before relying on them.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import LLMResult

D = Decimal
PER_TOKEN = D(1) / D(1_000_000)


@dataclass(frozen=True, slots=True)
class PriceCard:
    input: Decimal
    output: Decimal
    cache_read: Decimal
    cache_write: Decimal  # shortest retention: Anthropic 5 min, OpenAI 30 min
    long_prompt_threshold: int | None = None  # prompt size that triggers long-context rates
    long_input_multiplier: Decimal = D(1)  # applies to fresh, cached and cache-write input
    long_output_multiplier: Decimal = D(1)


PRICES: dict[str, PriceCard] = {
    # OpenAI bills prompts over 272K tokens at 2x input and 1.5x output. That rule is
    # documented for Sol and Luna; Astra is assumed to follow it.
    "gpt-6.2-astra": PriceCard(D("8"), D("40"), D("0.40"), D("10"), 272_000, D(2), D("1.5")),
    "gpt-6.2-sol": PriceCard(D("2"), D("10"), D("0.10"), D("2.50"), 272_000, D(2), D("1.5")),
    "gpt-6-luna": PriceCard(D("0.10"), D("0.50"), D("0.01"), D("0.125"), 272_000, D(2), D("1.5")),
    # Anthropic charges no long-context premium except on Haiku 5.5 (5x above 100K).
    "claude-fable-5-2": PriceCard(D("8"), D("40"), D("0.20"), D("10")),
    "claude-opus-5-5": PriceCard(D("4"), D("20"), D("0.20"), D("5")),
    "claude-sonnet-5-5": PriceCard(D("2"), D("10"), D("0.10"), D("2.50")),
    "claude-haiku-5-5": PriceCard(D("0.10"), D("0.50"), D("0.01"), D("0.125"), 100_000, D(5), D(5)),
}


def price_for(model_name: str) -> PriceCard | None:
    """Match a provider-reported name, including dated snapshots, by longest prefix."""
    matches = [key for key in PRICES if model_name.startswith(key)]
    return PRICES[max(matches, key=len)] if matches else None


def call_cost(card: PriceCard, usage: UsageMetadata) -> Decimal:
    """Cost of ONE model call. Long-context tiers are per request, so never sum first."""
    details = usage.get("input_token_details") or {}
    cache_read = details.get("cache_read") or 0
    cache_write = details.get("cache_creation") or 0
    prompt = usage["input_tokens"]  # LangChain reports the full prompt, cache included
    fresh = max(prompt - cache_read - cache_write, 0)
    is_long = card.long_prompt_threshold is not None and prompt > card.long_prompt_threshold
    k_in = card.long_input_multiplier if is_long else D(1)
    k_out = card.long_output_multiplier if is_long else D(1)
    input_cost = (fresh * card.input + cache_read * card.cache_read + cache_write * card.cache_write) * k_in
    output_cost = usage["output_tokens"] * card.output * k_out  # includes reasoning tokens
    return (input_cost + output_cost) * PER_TOKEN


@dataclass(frozen=True, slots=True)
class CallRecord:
    model_name: str
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None  # None when the model has no price card


class CostTracker(BaseCallbackHandler):
    """Prices every chat-model call as it completes. Thread-safe; attach via callbacks."""

    def __init__(self) -> None:
        self.calls: list[CallRecord] = []
        self._lock = threading.Lock()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if message is None or not usage:
                    continue
                name = message.response_metadata.get("model_name", "unknown")
                card = price_for(name)
                record = CallRecord(
                    model_name=name,
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    cost_usd=call_cost(card, usage) if card else None,
                )
                with self._lock:
                    self.calls.append(record)

    @property
    def total_usd(self) -> Decimal:
        return sum((c.cost_usd for c in self.calls if c.cost_usd is not None), D(0))

    @property
    def unpriced_models(self) -> set[str]:
        return {c.model_name for c in self.calls if c.cost_usd is None}
