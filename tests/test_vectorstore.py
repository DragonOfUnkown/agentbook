"""Index contracts: persistence, idempotent sync, clean-up of stale chunks, filters, thresholds."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from langchain_core.documents import Document

from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.offline import HashEmbeddings
from agentbook.vectorstore import delete_source, open_store, record_manager, retriever, scored_search, sync

DATA = Path(__file__).parents[1] / "examples" / "data"


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    shutil.copytree(DATA, tmp_path / "data")
    return tmp_path / "data"


def load(folder: Path) -> list[Document]:
    return list(chunk_documents(iter_documents([folder])))


def test_store_survives_reopening(corpus: Path, tmp_path: Path) -> None:
    store = open_store(tmp_path / "index", HashEmbeddings())
    sync(store, load(corpus), record_manager(tmp_path))
    reopened = open_store(tmp_path / "index", HashEmbeddings())
    assert len(reopened.get(include=[])["ids"]) == len(load(corpus))


def test_resync_skips_unchanged_chunks_even_after_a_later_load(corpus: Path, tmp_path: Path) -> None:
    store, manager = open_store(None, HashEmbeddings()), record_manager(tmp_path)
    first = sync(store, load(corpus), manager)
    later = [Document(c.page_content, id=c.id, metadata={**c.metadata, "loaded_at": "2027-01-01T00:00:00+00:00"})
             for c in load(corpus)]
    second = sync(store, later, manager)
    assert second["num_added"] == 0 and second["num_skipped"] == first["num_added"]


def test_an_edited_source_replaces_only_its_own_chunks(corpus: Path, tmp_path: Path) -> None:
    store, manager = open_store(None, HashEmbeddings()), record_manager(tmp_path)
    sync(store, load(corpus), manager)
    incident = corpus / "incident-2026-11-03.txt"
    incident.write_text(incident.read_text().replace("47 minutes", "48 minutes"))
    result = sync(store, load(corpus), manager)
    assert result["num_added"] >= 1 and result["num_deleted"] == result["num_added"]
    texts = store.get(where={"source": str(incident)})["documents"]
    assert any("48 minutes" in t for t in texts) and not any("47 minutes" in t for t in texts)


def test_metadata_filter_and_score_threshold(corpus: Path) -> None:
    store = open_store(None, HashEmbeddings())
    store.add_documents(load(corpus))
    hits = scored_search(store, "replication lag", k=3, where={"kind": "pdf"})
    assert hits and all(doc.metadata["kind"] == "pdf" for doc, _ in hits)
    assert retriever(store, min_score=0.25).invoke("best pizza in Naples") == []


def test_delete_source_removes_every_chunk_of_that_source(corpus: Path) -> None:
    store = open_store(None, HashEmbeddings())
    chunks = load(corpus)
    store.add_documents(chunks, ids=[c.id for c in chunks])
    source = str(corpus / "runbook.pdf")
    assert delete_source(store, source) == sum(c.metadata["source"] == source for c in chunks)
    assert store.get(where={"source": source}, include=[])["ids"] == []
