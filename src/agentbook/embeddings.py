"""Embedding models through one factory, with a content-addressed cache (Section 4.3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from langchain.embeddings import init_embeddings
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.embeddings import Embeddings
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentbook.llm import parse_spec


class EmbeddingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENTBOOK_", env_file=".env", extra="ignore")

    embedding_model: str = "openai:text-embedding-3-small"
    embedding_cache_dir: Path = Path(".cache/embeddings")
    embedding_batch_size: int = 64


def build_embeddings(spec: str | None = None, *, settings: EmbeddingSettings | None = None,
                     **kwargs: Any) -> Embeddings:
    """`provider:model`, as for chat models; the provider package must be installed."""
    provider, model = parse_spec(spec or (settings or EmbeddingSettings()).embedding_model)
    return init_embeddings(model, provider=provider, **kwargs)


def cached(underlying: Embeddings, *, namespace: str, cache_dir: Path, batch_size: int = 64) -> Embeddings:
    """Cache document and query vectors on disk, keyed by model namespace and text hash.

    The namespace must change whenever the model or its dimensions change: vectors from two
    models are not comparable, and a shared cache would silently mix them.
    """
    return CacheBackedEmbeddings.from_bytes_store(
        underlying,
        LocalFileStore(cache_dir),
        namespace=namespace,
        batch_size=batch_size,
        query_embedding_cache=True,
        key_encoder="sha256",
    )


def cosine_matrix(vectors: Sequence[Sequence[float]]) -> np.ndarray:
    """Pairwise cosine similarity: normalize the rows, then one matrix product."""
    m = np.asarray(vectors, dtype=np.float64)
    m /= np.linalg.norm(m, axis=1, keepdims=True)
    return m @ m.T
