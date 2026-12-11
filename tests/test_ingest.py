"""The loading and chunking contract every later chapter relies on."""

from __future__ import annotations

import inspect
from pathlib import Path

from agentbook.chunking import ChunkPolicy, approx_tokens, chunk_documents
from agentbook.ingest import iter_documents
from examples.ch04_loaders import serve

DATA = Path(__file__).parents[1] / "examples" / "data"


def test_loading_is_lazy() -> None:
    assert inspect.isgenerator(iter_documents([DATA]))


def test_metadata_is_flat_and_complete() -> None:
    for doc in iter_documents([DATA]):
        assert {"source", "kind", "doc_id", "content_sha256", "loaded_at"} <= set(doc.metadata)
        assert all(isinstance(v, str | int | float | bool) for v in doc.metadata.values())


def test_pdf_pages_count_from_one() -> None:
    pages = [d.metadata["page"] for d in iter_documents([DATA / "runbook.pdf"])]
    assert pages == [1, 2]


def test_web_pages_load_with_title_and_text() -> None:
    with serve(DATA) as base:
        (page,) = iter_documents([f"{base}/status.html"])
    assert page.metadata["kind"] == "html" and page.metadata["title"] == "Northwind status"
    assert "Checkout: degraded performance" in page.page_content


def test_chunks_respect_the_budget_and_keep_their_section() -> None:
    chunks = list(chunk_documents(iter_documents([DATA]), ChunkPolicy(60, 10)))
    assert max(approx_tokens(c.page_content) for c in chunks) <= 60
    sections = {c.metadata.get("section") for c in chunks if c.metadata["kind"] == "markdown"}
    assert "Northwind platform handbook > On-call > Paging policy" in sections


def test_chunk_ids_are_stable_across_runs() -> None:
    first = [c.id for c in chunk_documents(iter_documents([DATA]))]
    second = [c.id for c in chunk_documents(iter_documents([DATA]))]
    assert first == second and len(set(first)) == len(first)
