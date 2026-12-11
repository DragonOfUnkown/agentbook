"""Every deploy-time knob in one typed object, read from AGENT_* variables (Section 8.6)."""

from __future__ import annotations

import secrets
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore")

    # tenant -> SHA-256 hex digest of that tenant's API key. Raw keys never sit in config.
    api_keys: dict[str, str] = Field(default_factory=dict)
    # Render injects DATABASE_URL from the managed database; AGENT_DATABASE_URL wins if both exist.
    database_url: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AGENT_DATABASE_URL", "DATABASE_URL"))
    docs_dir: Path = Path("examples/data")

    rate_per_minute: float = Field(default=30, gt=0)  # sustained requests per tenant
    burst: int = Field(default=10, ge=1)  # requests a tenant may make at once
    max_message_chars: int = Field(default=4_000, gt=0)
    request_token_budget: int = Field(default=20_000, gt=0)
    model_call_limit: int = Field(default=8, gt=0)
    context_window_tokens: int = Field(default=16_000, gt=0)
    reserve_output_tokens: int = Field(default=1_500, gt=0)

    cache_threshold: float = Field(default=0.92, gt=0, le=1)  # calibrate per embedding model
    cache_ttl_s: float = Field(default=3_600, gt=0)
    prompt_version: str = "agent-v1"
    corpus_version: str = "2026-12-01"

    allowed_link_domains: list[str] = ["northwind.example"]
    canary: SecretStr = Field(default_factory=lambda: SecretStr(f"CANARY-{secrets.token_hex(6)}"))
    cors_origins: list[str] = []

    @field_validator("api_keys")
    @classmethod
    def _digests_only(cls, keys: dict[str, str]) -> dict[str, str]:
        for tenant, digest in keys.items():
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"api_keys[{tenant!r}] must be a lowercase SHA-256 hex digest, not a key")
        return keys
