"""Section 5.2: the same three questions through six retrieval strategies."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_core.messages import BaseMessage
from langchain_core.stores import InMemoryStore

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.ingest import iter_documents
from agentbook.offline import HashEmbeddings
from agentbook.retrieval import expanded_then_filtered, hybrid, multi_query, similarity_filtered, small_to_big
from agentbook.testing import ScriptedChatModel
from agentbook.vectorstore import open_store, retriever

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
QUESTIONS = {
    "Who signs off on a Friday release?": "Friday deployment approval\nrelease windows engineering manager",
    "What went wrong with checkout in November?": "checkout latency incident report\npayments connection pool",
    "How do I promote a replica?": "database failover runbook\ndb promote replica replication lag",
}

embeddings = HashEmbeddings()
docs = list(iter_documents([DATA]))
chunks = list(chunk_documents(docs))
store = open_store(None, embeddings, collection="chunks")
store.add_documents(chunks, ids=[c.id for c in chunks])
dense = retriever(store, k=3)


def expand(messages: list[BaseMessage]) -> str:
    """Stands in for a fast model asked to rewrite the question (Listing 5.5's prompt)."""
    prompt = messages[-1].text
    return next(variants for question, variants in QUESTIONS.items() if question in prompt)


llm = ScriptedChatModel(responder=expand)
parents = small_to_big(open_store(None, embeddings, collection="children"), InMemoryStore(), k=3)
parents.add_documents(docs)

strategies = {
    "dense": dense,
    "bm25": BM25Retriever(docs=chunks, k=3),
    "hybrid": hybrid(dense, chunks, k=3),
    "multi-query": multi_query(dense, llm),
    "expanded+filtered": expanded_then_filtered(dense, llm, embeddings, threshold=0.09, k=3),
    "small-to-big": parents,
}

if __name__ == "__main__":
    for question in QUESTIONS:
        print(question)
        for name, strategy in strategies.items():
            found = strategy.invoke(question)[:3]
            where = [f"{Path(d.metadata['source']).name}:{d.metadata.get('page') or d.metadata.get('section', '').split(' > ')[-1]}"
                     for d in found]
            print(f"  {name:<18}{len(found)} | " + ", ".join(where))
    big = parents.invoke("How do I promote a replica?")[0]
    print("small-to-big returns", len(big.page_content), "chars around the matching", "40-token child")
