"""Advanced retrieval: query expansion, compression, hybrid fusion and small-to-big (Section 5.2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever, ParentDocumentRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.stores import BaseStore
from langchain_core.vectorstores import VectorStore
from pydantic import ConfigDict

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import ChunkPolicy
from agentbook.embeddings import cosine_matrix

EXPAND_PROMPT = PromptTemplate.from_template(
    "Rewrite the question below as three different search queries for an internal "
    "documentation index. Vary the vocabulary: use synonyms, the likely section title, and "
    "the terms a runbook would use. One query per line, no numbering.\n\nQuestion: {question}"
)


def multi_query(retriever: BaseRetriever, llm: BaseChatModel) -> MultiQueryRetriever:
    """One model call turns the question into several queries; results are unioned and de-duplicated."""
    return MultiQueryRetriever.from_llm(retriever=retriever, llm=llm, prompt=EXPAND_PROMPT, include_original=True)


class SimilarityFilter(BaseDocumentCompressor):
    """Keep documents whose cosine similarity to the query reaches `threshold`, best first.

    langchain-classic's EmbeddingsFilter does the same, but imports the sunset langchain-community.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    embeddings: Embeddings
    threshold: float
    k: int | None = None

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Any = None) -> Sequence[Document]:
        if not documents:
            return []
        vectors = [self.embeddings.embed_query(query), *self.embeddings.embed_documents(
            [d.page_content for d in documents])]
        scores = cosine_matrix(vectors)[0, 1:]
        ranked = sorted(range(len(documents)), key=lambda i: scores[i], reverse=True)
        return [documents[i] for i in ranked if scores[i] >= self.threshold][: self.k]


def similarity_filtered(retriever: BaseRetriever, embeddings: Embeddings, *, threshold: float,
                        k: int | None = None) -> ContextualCompressionRetriever:
    """Re-score every retrieved chunk against the original question and drop weak ones. No LLM call."""
    compressor = SimilarityFilter(embeddings=embeddings, threshold=threshold, k=k)
    return ContextualCompressionRetriever(base_compressor=compressor, base_retriever=retriever)


def llm_extracted(retriever: BaseRetriever, llm: BaseChatModel) -> ContextualCompressionRetriever:
    """Keep only the sentences a model judges relevant: precise, but one model call per chunk."""
    return ContextualCompressionRetriever(base_compressor=LLMChainExtractor.from_llm(llm), base_retriever=retriever)


def hybrid(dense: BaseRetriever, chunks: Sequence[Document], *, k: int = 4,
           weights: tuple[float, float] = (0.5, 0.5)) -> EnsembleRetriever:
    """Dense and BM25 rankings fused with weighted reciprocal rank fusion: sum of w / (rank + 60)."""
    return EnsembleRetriever(retrievers=[dense, BM25Retriever(docs=list(chunks), k=k)], weights=list(weights))


def small_to_big(vectorstore: VectorStore, docstore: BaseStore[str, Document], *,
                 child: ChunkPolicy = ChunkPolicy(40, 0), parent: ChunkPolicy = ChunkPolicy(240, 0),
                 k: int = 4) -> ParentDocumentRetriever:
    """Search small chunks for precision, return their larger parents for context."""
    return ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        child_splitter=child.splitter(),
        parent_splitter=parent.splitter(),
        id_key="parent_id",  # the default, "doc_id", would overwrite our own doc_id metadata
        search_kwargs={"k": k},
    )


def expanded_then_filtered(retriever: BaseRetriever, llm: BaseChatModel, embeddings: Embeddings, *,
                           threshold: float, k: int = 6) -> ContextualCompressionRetriever:
    """Multi-query widens recall; the similarity filter, scored against the original question, restores precision."""
    return similarity_filtered(multi_query(retriever, llm), embeddings, threshold=threshold, k=k)
