"""Section 4.4: index the corpus into Chroma on disk, re-sync it, reopen it and query it."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.offline import HashEmbeddings
from agentbook.vectorstore import open_store, record_manager, retriever, scored_search, sync

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
embeddings = HashEmbeddings()  # Listing 4.6; swap in build_embeddings() for a hosted model


def show(hits: list) -> None:
    for doc, score in hits:
        where = doc.metadata.get("section") or f"page {doc.metadata.get('page', '-')}"
        print(f"  {score:.2f}  {Path(doc.metadata['source']).name:<24} {where}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        store, manager = open_store(path, embeddings), record_manager(path)
        print("first sync: ", sync(store, chunk_documents(iter_documents([DATA])), manager))
        print("second sync:", sync(store, chunk_documents(iter_documents([DATA])), manager))

        reopened = open_store(path, embeddings)  # a new process would see the same data
        print("chunks on disk:", len(reopened.get(include=[])["ids"]))

        print("scored search: who is paged for a SEV2 alert?")
        show(scored_search(reopened, "who is paged for a SEV2 alert", k=3))
        print("filtered to the PDF:")
        show(scored_search(reopened, "replication lag failover", k=2, where={"kind": "pdf"}))

        gated = retriever(reopened, k=3, min_score=0.25)
        print("thresholded retriever, off-topic query:", gated.invoke("best pizza in Naples"))
