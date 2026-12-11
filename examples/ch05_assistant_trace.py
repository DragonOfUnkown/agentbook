"""Section 5.4: two turns with the AI Research Assistant, offline, and the state they leave behind."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage

from agentbook.offline import HashEmbeddings
from agentbook.testing import ScriptedChatModel, tool_reply
from research_assistant.graph import AssistantModels, ask, build_assistant, checkpointer
from research_assistant.indexing import build_index, open_retriever

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
FACTS = {"audit logs": "Audit logs are kept for 400 days", "traces": "Traces are kept for 14 days"}


def fast_reply(messages: list[BaseMessage]) -> str:
    """Condenses follow-ups and expands queries, as a fast-tier model would."""
    prompt = messages[-1].text
    if prompt.startswith("And traces"):
        return "How long are traces kept?"
    topic = "traces" if "traces" in prompt else "audit logs"
    return f"{topic} retention period\ndata retention policy\nhow many days are {topic} stored"


def strong_reply(messages: list[BaseMessage]) -> AIMessage:
    """Answers from the numbered source that states the fact, as a grounded model would."""
    prompt = messages[-1].text
    topic = "traces" if "traces" in prompt.split("Question:")[-1] else "audit logs"
    number = next(int(n) for n, body in re.findall(r"\[(\d+)\][^\n]*\n([^\[]*)", prompt) if topic in body)
    return tool_reply("ResearchNotes", {
        "answer": f"{FACTS[topic]} [{number}].",
        "findings": [{"claim": f"{FACTS[topic]}.", "citations": [number]}],
        "answerable": True,
        "follow_up_questions": ["How long are application logs kept?"],
    })


if __name__ == "__main__":
    embeddings = HashEmbeddings()
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp)
        print(build_index([DATA], index, embeddings))
        models = AssistantModels(fast=[ScriptedChatModel(responder=fast_reply)],
                                 strong=[ScriptedChatModel(responder=strong_reply)])
        assistant = build_assistant(open_retriever(index, embeddings), embeddings, models,
                                    checkpointer(index / "sessions.sqlite"))

        first = ask(assistant, "How long are audit logs kept?", session="ops-1")
        print(first.answer, "| sources:", [s.locator for s in first.sources])
        second = ask(assistant, "And traces?", session="ops-1")
        print(second.model_dump_json(indent=2, exclude={"sources": {"__all__": {"excerpt"}}}))

        snapshot = assistant.get_state({"configurable": {"thread_id": "ops-1"}})
        print("thread ops-1 holds", len(snapshot.values["messages"]), "messages; next:", snapshot.next)
