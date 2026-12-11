from __future__ import annotations

import pytest

from agentbook.config import Settings
from agentbook.llm import Tier, build_chat_model, parse_spec, tier_models, with_provider_fallbacks
from agentbook.testing import FailingChatModel, ScriptedChatModel


def test_spec_requires_an_explicit_provider() -> None:
    assert parse_spec("openai:gpt-6.2-sol") == ("openai", "gpt-6.2-sol")
    with pytest.raises(ValueError):
        parse_spec("gpt-6.2-sol")


def test_temperature_is_dropped_where_the_profile_rejects_it(settings: Settings) -> None:
    sonnet = build_chat_model("anthropic:claude-sonnet-5-5", temperature=0.2, settings=settings)
    luna = build_chat_model("openai:gpt-6-luna", temperature=0.2, settings=settings)
    assert sonnet.temperature is None
    assert luna.temperature == 0.2


def test_effort_is_applied_only_where_supported(settings: Settings) -> None:
    opus = build_chat_model("anthropic:claude-opus-5-5", effort="low", settings=settings)
    haiku = build_chat_model("anthropic:claude-haiku-5-5", effort="low", settings=settings)
    assert opus.reasoning_effort == "low"
    assert haiku.reasoning_effort is None


def test_models_of_one_provider_share_one_rate_limiter(settings: Settings) -> None:
    luna = build_chat_model("openai:gpt-6-luna", settings=settings)
    sol = build_chat_model("openai:gpt-6.2-sol", settings=settings)
    sonnet = build_chat_model("anthropic:claude-sonnet-5-5", settings=settings)
    assert luna.rate_limiter is sol.rate_limiter
    assert sonnet.rate_limiter is not luna.rate_limiter


def test_tier_models_are_primary_then_fallback(settings: Settings) -> None:
    primary, fallback = tier_models(Tier.BALANCED, settings=settings)
    assert primary.model == "claude-sonnet-5-5"
    assert fallback.model_name == "gpt-6.2-sol"


def test_transient_failure_falls_back_to_the_next_provider() -> None:
    down = FailingChatModel()  # raises TimeoutError
    model = with_provider_fallbacks([down, ScriptedChatModel.of("served by the fallback")])
    assert model.invoke("hi").content == "served by the fallback"
    assert down.calls == 1


def test_non_transient_failure_does_not_fall_back() -> None:
    broken = FailingChatModel(error=ValueError("malformed request"))
    model = with_provider_fallbacks([broken, ScriptedChatModel.of("never used")])
    with pytest.raises(ValueError):
        model.invoke("hi")
