"""Sparse, hybrid and small-to-big retrieval on the sample corpus."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.offline import HashEmbeddings
from agentbook.retrieval import hybrid, small_to_big
from agentbook.vectorstore import open_store, retriever

DATA = Path(__file__).parents[1] / "examples" / "data"


def test_bm25_prefers_rare_terms_and_ignores_misses() -> None:
    docs = [Document("payments pool size 5"), Document("pool party schedule"), Document("unrelated text")]
    bm25 = BM25Retriever(docs=docs, k=3)
    assert [d.page_content for d in bm25.invoke("payments pool")] == ["payments pool size 5", "pool party schedule"]


def test_hybrid_fuses_and_deduplicates() -> None:
    chunks = list(chunk_documents(iter_documents([DATA])))
    store = open_store(None, HashEmbeddings())
    store.add_documents(chunks, ids=[c.id for c in chunks])
    found = hybrid(retriever(store, k=3), chunks, k=3).invoke("connection pool payments")
    assert found and "pool" in found[0].page_content
    assert len({d.page_content for d in found}) == len(found)


def test_small_to_big_returns_parents_and_keeps_doc_id() -> None:
    docs = list(iter_documents([DATA / "handbook.md"]))
    parents = small_to_big(open_store(None, HashEmbeddings(), collection="kids"), InMemoryStore(), k=2)
    parents.add_documents(docs)
    (first, *_) = parents.invoke("Friday deployments approval")
    assert len(first.page_content) > 300  # a parent, not a 40-token child
    assert first.metadata["doc_id"] == docs[0].metadata["doc_id"]
