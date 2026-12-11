"""Section 4.2: how chunk size and overlap change what a retriever can return."""

from __future__ import annotations

import os
from pathlib import Path
from statistics import mean

from agentbook.chunking import ChunkPolicy, approx_tokens, chunk_documents
from agentbook.ingest import iter_documents

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
docs = list(iter_documents([DATA]))  # the local files only

if __name__ == "__main__":
    print(f"{'policy':<14}{'chunks':>7}{'mean tok':>10}{'max tok':>9}")
    for size, overlap in [(60, 0), (120, 20), (240, 40), (480, 0)]:
        chunks = list(chunk_documents(docs, ChunkPolicy(size, overlap)))
        sizes = [approx_tokens(c.page_content) for c in chunks]
        print(f"{size:>4} / {overlap:<6}{len(chunks):>9}{mean(sizes):>10.0f}{max(sizes):>9}")

    chunks = list(chunk_documents(docs))  # the default policy: 120 tokens, 20 overlap
    rollback = next(c for c in chunks if "Rollbacks" in c.metadata.get("section", ""))
    print("\nsection:", rollback.metadata["section"], "| start_index:", rollback.metadata["start_index"])
    print("id:     ", rollback.id)
    for chunk in (c for c in chunks if c.metadata["kind"] == "code"):
        print("code chunk starts:", chunk.page_content.splitlines()[0])
    pages = sorted({c.metadata["page"] for c in chunks if c.metadata["kind"] == "pdf"})
    print("pdf pages kept on chunks:", pages)
