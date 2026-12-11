"""Conversation memory on LangGraph persistence: threads, token windows and summaries (Section 5.3).

`RunnableWithMessageHistory` (deprecated since langchain-core 1.3.3) and `BaseChatMessageHistory`
(since 1.6.4) are both scheduled for removal in 2.0. A checkpointer keyed by thread ID replaces them.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AnyMessage, HumanMessage, RemoveMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph


class ChatState(MessagesState):
    summary: str  # what the summarizer kept from turns that were removed


def sqlite_checkpointer(path: Path, *, allowed_types: Sequence[tuple[str, str]] = ()) -> SqliteSaver:
    """Durable thread state in one SQLite file: survives restarts, not for many writers.

    `allowed_types` lists (module, class) pairs of your own types stored in state. Unlisted
    types still load today with a warning; strict mode (LANGGRAPH_STRICT_MSGPACK) blocks them.
    """
    serde = JsonPlusSerializer(allowed_msgpack_modules=list(allowed_types))
    saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False), serde=serde)
    saver.setup()
    return saver


def window(max_tokens: int) -> Runnable[list[AnyMessage], list[AnyMessage]]:
    """The newest messages that fit `max_tokens`, starting on a human turn, system message kept."""
    return trim_messages(
        max_tokens=max_tokens,
        token_counter=count_tokens_approximately,
        strategy="last",
        start_on="human",
        include_system=True,
    )


SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Update the running summary with the new messages, in at most four sentences. "
               "Keep names, numbers, decisions and open questions. Drop greetings.\n\n"
               "Current summary: {summary}"),
    MessagesPlaceholder("messages"),
])


def summary_update(messages: list[AnyMessage], summary: str | None, summarizer: BaseChatModel, *,
                   keep_last: int = 4) -> dict[str, Any]:
    """Fold all but the last turns into the running summary and remove them from state."""
    cut = len(messages) - keep_last
    while cut > 0 and not isinstance(messages[cut], HumanMessage):
        cut -= 1  # never separate an answer from its question
    if cut <= 0:
        return {}
    chain = SUMMARY_PROMPT | summarizer | StrOutputParser()
    new_summary = chain.invoke({"summary": summary or "none yet", "messages": messages[:cut]})
    return {"summary": new_summary, "messages": [RemoveMessage(id=m.id) for m in messages[:cut]]}


def conversation(
    respond: Runnable[list[AnyMessage], AnyMessage],
    checkpointer: BaseCheckpointSaver,
    *,
    window_tokens: int = 2_000,
    summarizer: BaseChatModel | None = None,
    summarize_above: int = 4_000,
    keep_last: int = 4,
) -> CompiledStateGraph:
    """A one-turn-per-invoke chat graph. The thread ID in the config selects the session."""

    def respond_node(state: ChatState) -> dict[str, Any]:
        summary = state.get("summary")
        context = [SystemMessage(f"Summary of the earlier conversation: {summary}")] if summary else []
        return {"messages": [respond.invoke(window(window_tokens).invoke([*context, *state["messages"]]))]}

    def route(state: ChatState) -> Literal["summarize", "__end__"]:
        too_long = count_tokens_approximately(state["messages"]) > summarize_above
        return "summarize" if summarizer is not None and too_long else END

    def summarize_node(state: ChatState) -> dict[str, Any]:
        assert summarizer is not None  # route() only sends us here when there is one
        return summary_update(state["messages"], state.get("summary"), summarizer, keep_last=keep_last)

    graph = StateGraph(ChatState)
    graph.add_node("respond", respond_node)
    graph.add_node("summarize", summarize_node)
    graph.add_edge(START, "respond")
    graph.add_conditional_edges("respond", route)
    graph.add_edge("summarize", END)
    return graph.compile(checkpointer=checkpointer, name="conversation")
