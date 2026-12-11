"""RAG contracts: cited sources resolve, bad citations are repaired, no context means no model call."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from agentbook.rag import NO_CONTEXT, GroundedAnswer, build_rag_chain, citations_within, format_sources
from agentbook.testing import ScriptedChatModel, tool_reply


class Fixed(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager: object) -> list[Document]:
        return self.docs


DOCS = [Document("Traces are kept for 14 days.", metadata={"source": "handbook.md", "section": "Retention"}),
        Document("SEV2 pages the primary.", metadata={"source": "handbook.md", "section": "Paging"})]


def grounded(answer: str, citations: list[int], answerable: bool = True) -> object:
    return tool_reply("GroundedAnswer", {"answer": answer, "citations": citations, "answerable": answerable})


def test_only_cited_sources_are_returned() -> None:
    chain = build_rag_chain(Fixed(docs=DOCS), [ScriptedChatModel.of(grounded("14 days [1].", [1]))])
    result = chain.invoke({"question": "How long are traces kept?"})
    assert result.grounded and [s.locator for s in result.sources] == ["Retention"]


def test_an_unknown_citation_is_repaired() -> None:
    model = ScriptedChatModel.of(grounded("14 days [7].", [7]), grounded("14 days [1].", [1]))
    result = build_rag_chain(Fixed(docs=DOCS), [model]).invoke({"question": "Traces?"})
    assert result.answer == "14 days [1]." and len(model.received) == 2
    assert "match no source" in model.received[1][-1].text


def test_no_context_skips_the_model() -> None:
    model = ScriptedChatModel.of()
    result = build_rag_chain(Fixed(docs=[]), [model]).invoke({"question": "Pizza?"})
    assert (result.answer, result.grounded, model.received) == (NO_CONTEXT, False, [])


def test_check_rejects_inline_citations_missing_from_the_sources() -> None:
    with pytest.raises(ValueError, match=r"\[3\]"):
        citations_within(2)(GroundedAnswer(answer="See [3].", citations=[1], answerable=True))


def test_sources_are_numbered_with_their_locators() -> None:
    assert format_sources(DOCS).startswith("[1] handbook.md | Retention\nTraces")
