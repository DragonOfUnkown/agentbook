"""Section 4.3: cosine geometry, and a cache that turns repeat embeddings into file reads."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from agentbook.embeddings import cached, cosine_matrix
from agentbook.offline import HashEmbeddings

SENTENCES = [
    "Roll back the payments service after a bad release.",
    "A bad release of the payments service is rolled back.",
    "Audit logs are kept for 400 days.",
    "How long do we keep audit logs?",
]


class Counting(Embeddings):
    """Counts the texts that reach the underlying model: what a provider would bill."""

    def __init__(self, inner: Embeddings) -> None:
        self.inner, self.texts = inner, 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.texts += len(texts)
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.texts += 1
        return self.inner.embed_query(text)


if __name__ == "__main__":
    vectors = HashEmbeddings().embed_documents(SENTENCES)
    print("dims:", len(vectors[0]), "| norms:", np.round(np.linalg.norm(vectors, axis=1), 6))
    print(np.round(cosine_matrix(vectors), 2))

    counting = Counting(HashEmbeddings())
    with tempfile.TemporaryDirectory() as tmp:
        store = cached(counting, namespace="hash-512", cache_dir=Path(tmp))
        for label, call in [
            ("4 documents", lambda: store.embed_documents(SENTENCES)),
            ("same 4 again", lambda: store.embed_documents(SENTENCES)),
            ("new query", lambda: store.embed_query("Who is paged for a SEV2?")),
            ("same query again", lambda: store.embed_query("Who is paged for a SEV2?")),
            ("query = a document", lambda: store.embed_query(SENTENCES[3])),
        ]:
            before = counting.texts
            call()
            print(f"{label:<20} texts sent to the model: {counting.texts - before}")
        print("cache files:", len(list(Path(tmp).iterdir())))
