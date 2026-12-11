"""Typed runtime configuration for every project in the book (Section 2.2)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings read from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTBOOK_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    # Credentials keep their standard names, so the SDKs and this class agree.
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    # Model routes as "provider:model-id": a primary and an optional fallback per tier.
    fast_model: str = "openai:gpt-6-luna"
    fast_fallback: str | None = "anthropic:claude-haiku-5-5"
    balanced_model: str = "anthropic:claude-sonnet-5-5"
    balanced_fallback: str | None = "openai:gpt-6.2-sol"
    frontier_model: str = "anthropic:claude-opus-5-5"
    frontier_fallback: str | None = "openai:gpt-6.2-astra"

    # Transport policy applied to every model the factory builds.
    request_timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    requests_per_second: float = Field(default=4.0, gt=0)

    # Input budget enforced before any model call (Section 2.6).
    max_input_tokens: int = Field(default=4_000, gt=0)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Tests construct Settings(...) directly instead."""
    return Settings()
