"""Structured output with capability-aware method choice and bounded repair (Section 2.5)."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)
Check = Callable[[Any], None]  # raises ValueError when a parsed object breaks a business rule


class StructuredOutputError(RuntimeError):
    """The model could not produce a valid object within the repair budget."""

    def __init__(self, schema: type[BaseModel], attempts: int, last_error: BaseException) -> None:
        super().__init__(f"{schema.__name__}: no valid output after {attempts} attempt(s): {last_error}")
        self.schema = schema
        self.attempts = attempts
        self.last_error = last_error


def structured_runnable(model: BaseChatModel, schema: type[BaseModel]) -> Runnable[Any, dict[str, Any]]:
    """`with_structured_output(include_raw=True)` with the strongest method the model has.

    Native JSON-schema decoding when the profile says the model supports it,
    tool calling otherwise. Models whose signature has no `method` use their default.
    """
    kwargs: dict[str, Any] = {"include_raw": True}
    if "method" in inspect.signature(model.with_structured_output).parameters:
        native = bool((model.profile or {}).get("structured_output"))
        kwargs["method"] = "json_schema" if native else "function_calling"
    return model.with_structured_output(schema, **kwargs)


def _as_messages(value: LanguageModelInput) -> list[BaseMessage]:
    if isinstance(value, PromptValue):
        return value.to_messages()
    if isinstance(value, str):
        return [HumanMessage(value)]
    return convert_to_messages(value)


def _judge(result: dict[str, Any], check: Check | None) -> tuple[Any, BaseException | None]:
    parsed, error = result.get("parsed"), result.get("parsing_error")
    if isinstance(error, ModelRefusalError):
        raise error  # a refusal is a decision, not a formatting slip: asking again rarely helps
    if error is None and parsed is None:
        error = ValueError("the model returned no structured output")
    if error is None and check is not None:
        try:
            check(parsed)
        except ValueError as exc:  # business-rule violation: worth one more try
            error = exc
    return parsed, error


def _feedback(raw: AIMessage | None, error: BaseException, schema_name: str) -> list[BaseMessage]:
    note = f"Your previous output was rejected: {error}. Reply again with a complete, corrected {schema_name}."
    if raw is None:
        return [HumanMessage(note)]
    calls = [*raw.tool_calls, *raw.invalid_tool_calls]
    if calls:  # every tool call needs a ToolMessage before the model may speak again
        return [raw, *(ToolMessage(note, tool_call_id=call["id"], status="error") for call in calls)]
    return [raw, HumanMessage(note)]


def structured_with_repair(
    model: BaseChatModel,
    schema: type[SchemaT],
    *,
    check: Check | None = None,
    max_repairs: int = 1,
) -> Runnable[LanguageModelInput, SchemaT]:
    """Parse, validate, and on failure show the model its error up to `max_repairs` times.

    Provider exceptions are not caught here: they propagate to retries and fallbacks.
    Refusals (`ModelRefusalError`) are re-raised at once rather than repaired.
    """
    inner = structured_runnable(model, schema)

    def run(value: LanguageModelInput, config: RunnableConfig) -> SchemaT:
        messages = _as_messages(value)
        error: BaseException = RuntimeError("no attempt made")
        for _ in range(max_repairs + 1):
            result = inner.invoke(messages, config)
            parsed, error = _judge(result, check)
            if error is None:
                return parsed
            messages = [*messages, *_feedback(result.get("raw"), error, schema.__name__)]
        raise StructuredOutputError(schema, max_repairs + 1, error)

    async def arun(value: LanguageModelInput, config: RunnableConfig) -> SchemaT:
        messages = _as_messages(value)
        error: BaseException = RuntimeError("no attempt made")
        for _ in range(max_repairs + 1):
            result = await inner.ainvoke(messages, config)
            parsed, error = _judge(result, check)
            if error is None:
                return parsed
            messages = [*messages, *_feedback(result.get("raw"), error, schema.__name__)]
        raise StructuredOutputError(schema, max_repairs + 1, error)

    return RunnableLambda(run, afunc=arun, name=f"structured[{schema.__name__}]")
