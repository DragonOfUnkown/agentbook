"""Offline stand-ins for hosted services, used by tests and examples that must not touch a network."""

from __future__ import annotations

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by do does for from how in is it of on or that the this to was what when "
    "who which with".split()
)


class HashEmbeddings(Embeddings):
    """Feature-hashed words and word pairs, L2-normalized.

    Texts that share words get similar vectors, which is enough to exercise retrieval logic.
    The vectors know nothing about meaning: "car" and "automobile" are unrelated here.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        words = [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]
        vector = [0.0] * self.dim
        for feature in [*words, *(f"{a} {b}" for a, b in zip(words, words[1:], strict=False))]:
            digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
            vector[digest % self.dim] += 1.0 if digest >> 63 else -1.0  # signed hashing
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
