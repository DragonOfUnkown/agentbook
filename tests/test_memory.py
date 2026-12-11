"""Thread-scoped memory: isolation, persistence across restarts, windows and summaries."""

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agentbook.memory import conversation, sqlite_checkpointer
from agentbook.testing import ScriptedChatModel


def turn(app, thread: str, text: str) -> str:
    out = app.invoke({"messages": [HumanMessage(text)]}, {"configurable": {"thread_id": thread}})
    return out["messages"][-1].text


def echo_count() -> ScriptedChatModel:
    return ScriptedChatModel(responder=lambda msgs: f"I see {len(msgs)} messages")


def test_threads_are_isolated() -> None:
    app = conversation(echo_count(), InMemorySaver())
    turn(app, "a", "one")
    turn(app, "a", "two")
    assert turn(app, "b", "hello") == "I see 1 messages"


def test_history_survives_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "threads.sqlite"
    turn(conversation(echo_count(), sqlite_checkpointer(db)), "a", "one")
    assert turn(conversation(echo_count(), sqlite_checkpointer(db)), "a", "two") == "I see 3 messages"


def test_the_window_limits_what_the_model_sees_not_what_is_stored() -> None:
    model = echo_count()
    app = conversation(model, InMemorySaver(), window_tokens=40)
    for n in range(5):
        turn(app, "a", f"message number {n} with a few words")
    stored = app.get_state({"configurable": {"thread_id": "a"}}).values["messages"]
    assert len(stored) == 10 and len(model.received[-1]) < 9


def test_summaries_replace_old_turns() -> None:
    summarizer = ScriptedChatModel(responder=lambda _: "They counted to four.")
    app = conversation(echo_count(), InMemorySaver(), summarizer=summarizer, summarize_above=30, keep_last=2)
    for n in range(4):
        turn(app, "a", f"counting {n} upward steadily")
    values = app.get_state({"configurable": {"thread_id": "a"}}).values
    assert values["summary"] == "They counted to four." and len(values["messages"]) == 2
