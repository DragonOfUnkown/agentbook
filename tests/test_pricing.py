from __future__ import annotations

from decimal import Decimal

from langchain_core.messages import AIMessage

from agentbook.pricing import PRICES, CostTracker, call_cost, price_for
from agentbook.testing import ScriptedChatModel


def test_dated_snapshots_match_by_prefix() -> None:
    assert price_for("gpt-6.2-sol-2026-11-17") is PRICES["gpt-6.2-sol"]
    assert price_for("mystery-model") is None


def test_cache_reads_are_discounted() -> None:
    usage = {
        "input_tokens": 10_000,
        "output_tokens": 1_000,
        "total_tokens": 11_000,
        "input_token_details": {"cache_read": 8_000},
    }
    # Sonnet 5.5: 2,000 fresh x $2 + 8,000 cached x $0.10 + 1,000 output x $10, per 1M tokens
    assert call_cost(PRICES["claude-sonnet-5-5"], usage) == Decimal("0.0148")


def test_long_prompt_tier_applies_per_request() -> None:
    haiku = PRICES["claude-haiku-5-5"]
    small = {"input_tokens": 60_000, "output_tokens": 0, "total_tokens": 60_000}
    large = {"input_tokens": 120_000, "output_tokens": 0, "total_tokens": 120_000}
    assert call_cost(haiku, small) * 2 == Decimal("0.012")  # two calls under 100K
    assert call_cost(haiku, large) == Decimal("0.06")  # one call over 100K: 5x rates


def test_tracker_prices_each_call_and_reports_unknown_models() -> None:
    usage = {"input_tokens": 1_000, "output_tokens": 500, "total_tokens": 1_500}
    model = ScriptedChatModel.of(
        AIMessage("a", usage_metadata=usage, response_metadata={"model_name": "gpt-6-luna"}),
        AIMessage("b", usage_metadata=usage, response_metadata={"model_name": "in-house-7b"}),
    )
    tracker = CostTracker()
    model.invoke("one", config={"callbacks": [tracker]})
    model.invoke("two", config={"callbacks": [tracker]})
    assert tracker.total_usd == Decimal("0.00035")  # 1,000 x $0.10 + 500 x $0.50, per 1M
    assert tracker.unpriced_models == {"in-house-7b"}
