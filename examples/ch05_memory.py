"""Section 5.3: sessions that survive a restart, a token window, and a summary that replaces old turns."""

from __future__ import annotations

import tempfile
from pathlib import Path

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from agentbook.memory import conversation, sqlite_checkpointer
from agentbook.testing import ScriptedChatModel


def reply(messages: list[AnyMessage]) -> str:
    """Answers 'what is my service' from whatever the prompt still contains."""
    question = messages[-1].text
    if question.startswith("My service is"):
        return "Noted."
    seen = [m.text for m in messages[:-1] if m.text.startswith(("My service is", "Summary"))]
    return f"From what I can see: {seen[-1]}" if seen else "I don't know your service yet."


model = ScriptedChatModel(responder=reply)
summarizer = ScriptedChatModel(responder=lambda _: "Alice owns the payments service; she asked about releases.")


def ask(app: CompiledStateGraph, session: str, text: str) -> str:
    state = app.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": session}})
    return state["messages"][-1].text  # the reply; summarizing only removes older messages


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "threads.sqlite"
        app = conversation(model, sqlite_checkpointer(db))
        ask(app, "alice", "My service is payments.")
        ask(app, "bob", "My service is search.")

        restarted = conversation(model, sqlite_checkpointer(db))  # a new process, same file
        print("alice:", ask(restarted, "alice", "What is my service?"))
        print("bob:  ", ask(restarted, "bob", "What is my service?"))

        for n in range(6):
            ask(restarted, "alice", f"Question {n}: what are the release windows for rollbacks?")
        narrow = conversation(model, sqlite_checkpointer(db), window_tokens=120)
        print("120-token window:", ask(narrow, "alice", "What is my service?"))

        summarizing = conversation(model, sqlite_checkpointer(db), window_tokens=120,
                                   summarizer=summarizer, summarize_above=150)
        print("with summary:    ", ask(summarizing, "alice", "What is my service?"))
        state = summarizing.get_state({"configurable": {"thread_id": "alice"}}).values
        print("messages kept:", len(state["messages"]), "| summary:", state["summary"])
        print("next turn:       ", ask(summarizing, "alice", "What is my service?"))
