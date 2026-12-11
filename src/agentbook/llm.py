"""The single place where chat models are built (Section 2.2)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from enum import StrEnum
from functools import lru_cache
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelTimeoutError,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable

from agentbook.config import Settings, get_settings

logger = logging.getLogger(__name__)

#: Failures worth retrying on another provider. Provider packages raise errors that
#: inherit from both their SDK's class and these langchain-core classes, so one tuple
#: covers every provider. Bad requests, auth failures and refusals are deliberately absent.
TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    ModelRateLimitError,  # HTTP 429
    ModelAPIError,  # HTTP 5xx, including Anthropic's 529 "overloaded"
    ModelConnectionError,
    ModelTimeoutError,
    TimeoutError,  # raised by test doubles and non-HTTP integrations
    ConnectionError,
)


class Tier(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    FRONTIER = "frontier"


def parse_spec(spec: str) -> tuple[str, str]:
    """Split 'provider:model-id'. An explicit provider avoids guessing from the name."""
    provider, sep, model_id = spec.partition(":")
    if not sep or not provider or not model_id:
        raise ValueError(f"expected 'provider:model-id', got {spec!r}")
    return provider, model_id


@lru_cache(maxsize=None)
def provider_rate_limiter(provider: str, requests_per_second: float) -> InMemoryRateLimiter:
    """One token bucket per provider per process, shared by all of its models."""
    return InMemoryRateLimiter(
        requests_per_second=requests_per_second,
        check_every_n_seconds=0.05,
        max_bucket_size=max(1.0, requests_per_second),
    )


def build_chat_model(
    spec: str,
    *,
    effort: str | None = None,
    temperature: float | None = None,
    settings: Settings | None = None,
    **overrides: Any,
) -> BaseChatModel:
    """Build a configured chat model from 'provider:model-id'.

    Capability-dependent parameters pass through the model's profile, so one call
    works for models that reject `temperature` or have no reasoning-effort levels.
    Construction makes no network calls.
    """
    s = settings or get_settings()
    provider, model_id = parse_spec(spec)
    transport: dict[str, Any] = {
        "timeout": s.request_timeout_s,
        "max_retries": s.max_retries,
        "rate_limiter": provider_rate_limiter(provider, s.requests_per_second),
    }
    secret = {"openai": s.openai_api_key, "anthropic": s.anthropic_api_key}.get(provider)
    if secret is not None:
        transport["api_key"] = secret

    model = init_chat_model(model_id, model_provider=provider, **transport)
    profile: Mapping[str, Any] = model.profile or {}

    tuning: dict[str, Any] = {}
    if temperature is not None:
        if profile.get("temperature", True):
            tuning["temperature"] = temperature
        else:
            logger.debug("%s ignores temperature; dropping it", spec)
    if effort is not None:
        if effort in (profile.get("reasoning_effort_levels") or ()):
            tuning["reasoning_effort"] = effort
        else:
            logger.debug("%s has no effort level %r; dropping it", spec, effort)
    if not tuning and not overrides:
        return model
    params = {**transport, **tuning, **overrides}  # explicit overrides win
    return init_chat_model(model_id, model_provider=provider, **params)


def tier_models(
    tier: Tier, *, settings: Settings | None = None, **kwargs: Any
) -> tuple[BaseChatModel, ...]:
    """The tier's primary model, then its fallback when one is configured."""
    s = settings or get_settings()
    primary, fallback = {
        Tier.FAST: (s.fast_model, s.fast_fallback),
        Tier.BALANCED: (s.balanced_model, s.balanced_fallback),
        Tier.FRONTIER: (s.frontier_model, s.frontier_fallback),
    }[tier]
    specs = [primary, *([fallback] if fallback else [])]
    return tuple(build_chat_model(spec, settings=s, **kwargs) for spec in specs)


def with_provider_fallbacks(runnables: Sequence[Runnable]) -> Runnable:
    """Try each runnable in order, moving on only after a transient provider failure."""
    primary, *fallbacks = runnables
    if not fallbacks:
        return primary
    return primary.with_fallbacks(fallbacks, exceptions_to_handle=TRANSIENT_ERRORS)
