"""Deterministic chat-model test doubles, used from Chapter 2 onward."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

Responder = Callable[[list[BaseMessage]], AIMessage | str]


class ScriptedChatModel(GenericFakeChatModel):
    """Replies from a script (in order) or a responder function; records every prompt.

    It accepts `bind_tools`, so `with_structured_output` works: script an AIMessage
    whose `tool_calls` carry the structured payload (see `tool_reply`).
    """

    messages: Iterator[AIMessage | str] = Field(default_factory=lambda: iter(()))
    responder: Responder | None = None
    received: list[list[BaseMessage]] = Field(default_factory=list)

    @classmethod
    def of(cls, *replies: AIMessage | str, **kwargs: Any) -> ScriptedChatModel:
        return cls(messages=iter(replies), **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.received.append(list(messages))
        if self.responder is None:
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        reply = self.responder(list(messages))
        message = AIMessage(content=reply) if isinstance(reply, str) else reply
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Text arrives as words and spaces (as GenericFakeChatModel sends it); tool calls arrive whole in
        one chunk, which GenericFakeChatModel cannot do. Usage and metadata ride on the last chunk."""
        message = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs).generations[0].message
        if message.tool_calls:
            yield ChatGenerationChunk(message=AIMessageChunk(
                content="", id=message.id, response_metadata=message.response_metadata,
                usage_metadata=message.usage_metadata, chunk_position="last",
                tool_call_chunks=[{"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                                  for i, c in enumerate(message.tool_calls)]))
            return
        pieces = re.split(r"(\s)", message.text)
        for i, piece in enumerate(pieces):
            last = i == len(pieces) - 1
            yield ChatGenerationChunk(message=AIMessageChunk(
                content=piece, id=message.id, chunk_position="last" if last else None,
                response_metadata=message.response_metadata if last else {},
                usage_metadata=message.usage_metadata if last else None))

    def bind_tools(self, tools: Any, *, tool_choice: Any = None, **kwargs: Any) -> ScriptedChatModel:
        return self  # the script, not the binding, decides what comes back

    @property
    def _llm_type(self) -> str:
        return "scripted"


def tool_reply(
    name: str,
    args: dict[str, Any],
    *,
    model_name: str = "scripted",
    usage: UsageMetadata | None = None,
) -> AIMessage:
    """An AIMessage that calls tool `name` with `args`: how structured output arrives."""
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": f"call_{uuid4().hex[:8]}", "type": "tool_call"}],
        response_metadata={"model_name": model_name},
        usage_metadata=usage,
    )


class FailingChatModel(BaseChatModel):
    """Raises `error` on every call: a stand-in for a provider outage."""

    error: Exception = Field(default_factory=lambda: TimeoutError("provider timed out"))
    calls: int = 0

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        raise self.error

    def bind_tools(self, tools: Any, **kwargs: Any) -> FailingChatModel:
        return self

    @property
    def _llm_type(self) -> str:
        return "failing"
