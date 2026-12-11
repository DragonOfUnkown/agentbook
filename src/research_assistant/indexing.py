"""Building and opening the assistant's index (Section 5.4): Chapter 4's pipeline, end to end."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.indexing import IndexingResult
from langchain_core.retrievers import BaseRetriever

from agentbook.chunking import ChunkPolicy, chunk_documents
from agentbook.ingest import iter_documents
from agentbook.vectorstore import open_store, record_manager, retriever, sync

COLLECTION = "research"


def build_index(sources: Iterable[str | Path], index_dir: Path, embeddings: Embeddings, *,
                policy: ChunkPolicy = ChunkPolicy()) -> IndexingResult:
    """Load, chunk and sync. Safe to re-run: unchanged chunks are skipped, stale ones removed."""
    index_dir.mkdir(parents=True, exist_ok=True)
    store = open_store(index_dir / "chroma", embeddings, collection=COLLECTION)
    chunks = chunk_documents(iter_documents(sources), policy)
    return sync(store, chunks, record_manager(index_dir, collection=COLLECTION))


def open_retriever(index_dir: Path, embeddings: Embeddings, *, k: int = 4) -> BaseRetriever:
    return retriever(open_store(index_dir / "chroma", embeddings, collection=COLLECTION), k=k)
