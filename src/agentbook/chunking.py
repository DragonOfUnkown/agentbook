"""Splitting Documents into retrievable chunks with stable IDs (Section 4.2)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import Language, MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

MARKDOWN_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def approx_tokens(text: str) -> int:
    """About four characters per token for English prose; no tokenizer download needed."""
    return math.ceil(len(text) / 4)


@dataclass(frozen=True)
class ChunkPolicy:
    chunk_tokens: int = 120
    overlap_tokens: int = 20

    def splitter(self, language: Language | None = None) -> RecursiveCharacterTextSplitter:
        options = {
            "chunk_size": self.chunk_tokens,
            "chunk_overlap": self.overlap_tokens,
            "length_function": approx_tokens,
            "add_start_index": True,
        }
        if language is None:
            return RecursiveCharacterTextSplitter(**options)
        return RecursiveCharacterTextSplitter.from_language(language, **options)


def chunk_id(chunk: Document) -> str:
    """Same source, position and text give the same ID, so re-indexing is an upsert."""
    meta = chunk.metadata
    key = "|".join(str(meta.get(k, "")) for k in ("doc_id", "page", "section", "start_index"))
    return hashlib.sha256(f"{key}|{chunk.page_content}".encode()).hexdigest()[:32]


def _sections(doc: Document) -> list[Document]:
    """Markdown splits at headings first; the heading path becomes `section` metadata."""
    splitter = MarkdownHeaderTextSplitter(MARKDOWN_HEADERS, strip_headers=False)
    sections = splitter.split_text(doc.page_content)
    levels = [key for _, key in MARKDOWN_HEADERS]
    for section in sections:
        path = " > ".join(section.metadata[key] for key in levels if key in section.metadata)
        section.metadata = {**doc.metadata, "section": path}
    return sections


def split(doc: Document, policy: ChunkPolicy) -> list[Document]:
    kind = doc.metadata["kind"]
    if kind == "markdown":
        return policy.splitter().split_documents(_sections(doc))
    if kind == "code":
        return policy.splitter(Language.PYTHON).split_documents([doc])
    return policy.splitter().split_documents([doc])  # text, html and one-page-per-document PDF


def chunk_documents(docs: Iterable[Document], policy: ChunkPolicy = ChunkPolicy()) -> Iterator[Document]:
    for doc in docs:
        for chunk in split(doc, policy):
            chunk.id = chunk_id(chunk)
            yield chunk
