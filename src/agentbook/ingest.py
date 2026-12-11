"""Loading files and web pages into Documents under one metadata contract (Section 4.1).

The loaders implement `BaseLoader` from langchain-core directly. The classic TextLoader,
WebBaseLoader and PyPDFLoader live in langchain-community, which is no longer maintained.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx
from bs4 import BeautifulSoup
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PdfReader

Kind = Literal["markdown", "text", "code", "pdf", "html"]
Scalar = str | int | float | bool
SUFFIX_KINDS: dict[str, Kind] = {".md": "markdown", ".txt": "text", ".py": "code", ".pdf": "pdf"}
USER_AGENT = "agentbook/0.3 (+https://example.invalid/agentbook)"


class TextFileLoader(BaseLoader):
    def __init__(self, path: Path) -> None:
        self.path = path

    def lazy_load(self) -> Iterator[Document]:
        yield Document(self.path.read_text(encoding="utf-8"))


class PdfLoader(BaseLoader):
    """One Document per page, numbered from 1, so a citation can name the page."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def lazy_load(self) -> Iterator[Document]:
        for number, page in enumerate(PdfReader(self.path).pages, start=1):
            yield Document(page.extract_text() or "", metadata={"page": number})


class WebPageLoader(BaseLoader):
    """Fetch one page and keep its readable text; scripts, navigation and footers are dropped."""

    def __init__(self, url: str, *, timeout: float = 10.0, client: httpx.Client | None = None) -> None:
        self.url, self.timeout = url, timeout
        self.client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True)

    def lazy_load(self) -> Iterator[Document]:
        response = self.client.get(self.url, timeout=self.timeout)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
            tag.decompose()
        title = soup.title.get_text(strip=True) if soup.title else ""
        body = soup.body or soup
        yield Document(body.get_text("\n", strip=True), metadata={"title": title})


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def loader_for(source: str) -> tuple[BaseLoader, Kind]:
    if source.startswith(("http://", "https://")):
        return WebPageLoader(source), "html"
    path = Path(source)
    kind = SUFFIX_KINDS.get(path.suffix.lower())
    if kind is None:
        raise ValueError(f"unsupported source: {source}")
    return (PdfLoader(path) if kind == "pdf" else TextFileLoader(path)), kind


def normalize(doc: Document, *, source: str, kind: Kind, loaded_at: str) -> Document:
    """Rebuild metadata from scratch: flat scalars only, the same keys for every source."""
    meta: dict[str, Scalar] = {
        "source": source,
        "kind": kind,
        "doc_id": sha256(source)[:16],
        "content_sha256": sha256(doc.page_content),
        "loaded_at": loaded_at,
    }
    if isinstance(page := doc.metadata.get("page"), int):
        meta["page"] = page
    if isinstance(title := doc.metadata.get("title"), str) and title.strip():
        meta["title"] = title.strip()
    return Document(page_content=doc.page_content, metadata=meta)


def expand(sources: Iterable[str | Path]) -> Iterator[str]:
    """Directories become their supported files, in a stable order; URLs pass through."""
    for raw in sources:
        path = Path(raw)
        if not str(raw).startswith(("http://", "https://")) and path.is_dir():
            yield from (str(p) for p in sorted(path.rglob("*")) if p.suffix.lower() in SUFFIX_KINDS)
        else:
            yield str(raw)


def iter_documents(sources: Iterable[str | Path]) -> Iterator[Document]:
    """Lazily load every source: nothing is read until the caller asks for the next document."""
    loaded_at = datetime.now(UTC).isoformat(timespec="seconds")
    for source in expand(sources):
        loader, kind = loader_for(source)
        for doc in loader.lazy_load():
            if doc.page_content.strip():
                yield normalize(doc, source=source, kind=kind, loaded_at=loaded_at)
