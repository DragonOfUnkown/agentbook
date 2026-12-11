"""A persistent Chroma index with incremental sync, scored search and retrievers (Section 4.4)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_classic.indexes import SQLRecordManager
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.indexing import IndexingResult, index
from langchain_core.retrievers import BaseRetriever

from agentbook.chunking import chunk_id

Where = dict[str, Any]


def open_store(path: Path | None, embeddings: Embeddings, *, collection: str = "handbook") -> Chroma:
    """Open (or create) a collection. Its distance metric is fixed when it is first created."""
    settings = chromadb.config.Settings(anonymized_telemetry=False, allow_reset=False)
    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(path) if path else None,  # None: in memory, gone at exit
        client_settings=settings,
        collection_metadata={"hnsw:space": "cosine"},  # relevance = 1 - cosine distance
    )


def record_manager(path: Path, *, collection: str = "handbook") -> SQLRecordManager:
    """Remembers which chunk IDs came from which source, so a re-run can skip and clean up."""
    manager = SQLRecordManager(f"chroma/{collection}", db_url=f"sqlite:///{path / 'records.sqlite'}")
    manager.create_schema()
    return manager


def sync(store: Chroma, chunks: Iterable[Document], manager: SQLRecordManager) -> IndexingResult:
    """Add new chunks, skip unchanged ones, delete chunks that vanished from a re-loaded source.

    IDs come from `chunk_id`, not from index()'s default hash of content plus metadata: that hash
    would include `loaded_at`, so every scheduled re-load would re-embed the whole corpus.
    """
    return index(chunks, manager, store, cleanup="incremental", source_id_key="source", key_encoder=chunk_id)


def delete_source(store: Chroma, source: str) -> int:
    ids = store.get(where={"source": source}, include=[])["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def scored_search(store: Chroma, query: str, *, k: int = 4, where: Where | None = None) -> list[tuple[Document, float]]:
    return store.similarity_search_with_relevance_scores(query, k=k, filter=where)


def retriever(store: Chroma, *, k: int = 4, min_score: float | None = None, where: Where | None = None) -> BaseRetriever:
    """The Retriever interface: a Runnable from a query string to a list of Documents."""
    search: dict[str, Any] = {"k": k, **({"filter": where} if where else {})}
    if min_score is None:
        return store.as_retriever(search_type="similarity", search_kwargs=search)
    return store.as_retriever(
        search_type="similarity_score_threshold", search_kwargs={**search, "score_threshold": min_score}
    )
