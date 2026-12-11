"""Section 5.1: a grounded answer with checked citations, a repaired citation, and the no-context path."""

from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage

from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.offline import HashEmbeddings
from agentbook.rag import build_rag_chain
from agentbook.testing import ScriptedChatModel, tool_reply
from agentbook.vectorstore import open_store, retriever

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root


def index_corpus() -> object:
    store = open_store(None, HashEmbeddings())
    chunks = list(chunk_documents(iter_documents([DATA])))
    store.add_documents(chunks, ids=[c.id for c in chunks])
    return store


def grounded_model() -> ScriptedChatModel:
    """Answers from whichever numbered source mentions audit logs; cites a missing source first."""
    attempts = 0

    def reply(messages: list[BaseMessage]) -> AIMessage:
        nonlocal attempts
        attempts += 1
        prompt = messages[1].text
        number = next(int(n) for n, body in re.findall(r"\[(\d+)\][^\n]*\n([^\[]*)", prompt) if "audit logs" in body)
        cited = 9 if attempts == 1 else number  # the first attempt cites a source that does not exist
        return tool_reply("GroundedAnswer", {
            "answer": f"Audit logs are kept for 400 days [{cited}].", "citations": [cited], "answerable": True,
        })

    return ScriptedChatModel(responder=reply)


if __name__ == "__main__":
    model = grounded_model()
    chain = build_rag_chain(retriever(index_corpus(), k=4, min_score=0.2), [model])

    result = chain.invoke({"question": "How long are audit logs kept?"})
    print(result.model_dump_json(indent=2, exclude={"sources": {"__all__": {"excerpt"}}}))
    print("model calls:", len(model.received))

    offline = chain.invoke({"question": "What is the best pizza in Naples?"})
    print(offline.answer, "| grounded:", offline.grounded, "| model calls:", len(model.received))
