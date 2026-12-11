"""Okapi BM25 as a LangChain retriever: the sparse half of hybrid search (Section 5.2)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25Retriever(BaseRetriever):
    """score(q, d) = sum over terms t in q of idf(t) * tf(t,d)(k1+1) / (tf(t,d) + k1(1 - b + b|d|/avgdl))."""

    docs: list[Document]
    k: int = 4
    k1: float = 1.5  # how fast repeated terms saturate
    b: float = 0.75  # how strongly long documents are penalized

    _tf: list[Counter[str]] = PrivateAttr(default_factory=list)
    _lengths: list[int] = PrivateAttr(default_factory=list)
    _idf: dict[str, float] = PrivateAttr(default_factory=dict)
    _avgdl: float = PrivateAttr(default=1.0)

    def model_post_init(self, context: Any) -> None:
        self._tf = [Counter(tokenize(doc.page_content)) for doc in self.docs]
        self._lengths = [sum(tf.values()) for tf in self._tf]
        self._avgdl = (sum(self._lengths) / len(self._lengths)) if self._lengths else 1.0
        n, df = len(self.docs), Counter(term for tf in self._tf for term in tf)
        self._idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for tf, length in zip(self._tf, self._lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self._avgdl)
            out.append(sum(self._idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if tf[t]))
        return out

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        ranked = sorted(enumerate(self.scores(query)), key=lambda pair: pair[1], reverse=True)
        return [self.docs[i] for i, score in ranked[: self.k] if score > 0]
