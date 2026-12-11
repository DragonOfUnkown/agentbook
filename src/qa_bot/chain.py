"""The Smart Q&A Bot pipeline (Section 2.6).

validate -> triage (fast model) -> route -> answer (fast | strong | decline) -> gate
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel

from agentbook.llm import with_provider_fallbacks
from agentbook.structured import structured_with_repair
from qa_bot.prompts import (
    ANSWER_PROMPT,
    ANSWER_VERSION,
    STREAM_PROMPT,
    STREAM_VERSION,
    TRIAGE_PROMPT,
    TRIAGE_VERSION,
)
from qa_bot.schemas import QAAnswer, Triage

Route = Literal["fast", "strong", "decline"]

DECLINED = QAAnswer(
    answer="I can't help with that request here.",
    key_points=[],
    confidence=1.0,
    caveats=["This service does not handle personal data, unlawful requests or live data."],
    follow_up_questions=[],
)
REFUSED_TRIAGE = Triage(category="out_of_scope", complexity="simple", language="en")


class InputTooLargeError(ValueError):
    """The request exceeds the per-request input budget."""


@dataclass(frozen=True)
class BotModels:
    """Chat models per role, primary first. Tests inject scripted models here."""

    triage: Sequence[BaseChatModel]
    fast: Sequence[BaseChatModel]
    strong: Sequence[BaseChatModel]


class BotResult(BaseModel):
    question: str
    triage: Triage
    route: Route
    answer: QAAnswer
    low_confidence: bool


def choose_route(triage: Triage) -> Route:
    if triage.category == "out_of_scope":
        return "decline"
    if triage.complexity == "complex" or triage.category == "comparison":
        return "strong"
    return "fast"


def _structured_step(
    models: Sequence[BaseChatModel],
    schema: type[BaseModel],
    prompt: ChatPromptTemplate,
    *,
    name: str,
    version: str,
) -> Runnable:
    # Structure each model first, then add fallbacks: every provider gets its own
    # method choice, and a parse failure never triggers a provider switch.
    resilient = with_provider_fallbacks([structured_with_repair(m, schema) for m in models])
    return (prompt | resilient).with_config(run_name=name, metadata={"prompt_version": version})


def _on_refusal(step: Runnable, substitute: BaseModel, *, name: str) -> Runnable:
    """A refusal is an answer: return a fixed result instead of failing the request."""
    return step.with_fallbacks(
        [RunnableLambda(lambda _: substitute, name=name)],
        exceptions_to_handle=(ModelRefusalError,),
    )


def validator(max_input_tokens: int) -> Runnable[dict[str, Any], dict[str, Any]]:
    def validate(inputs: dict[str, Any]) -> dict[str, Any]:
        question = str(inputs.get("question", "")).strip()
        if not question:
            raise ValueError("question must not be empty")
        history: list[BaseMessage] = list(inputs.get("history") or [])
        tokens = count_tokens_approximately([*history, HumanMessage(question)])
        if tokens > max_input_tokens:
            raise InputTooLargeError(f"input is ~{tokens} tokens; the limit is {max_input_tokens}")
        return {"question": question, "history": history}

    return RunnableLambda(validate, name="validate_input")


def triage_step(models: BotModels) -> Runnable[dict[str, Any], Triage]:
    return _on_refusal(
        _structured_step(models.triage, Triage, TRIAGE_PROMPT, name="triage", version=TRIAGE_VERSION),
        REFUSED_TRIAGE, name="triage_refused",
    )


def answerers(models: BotModels) -> dict[Route, Runnable]:
    """One answering runnable per route."""
    return {
        "fast": _on_refusal(
            _structured_step(models.fast, QAAnswer, ANSWER_PROMPT, name="answer_fast", version=ANSWER_VERSION),
            DECLINED, name="answer_refused",
        ),
        "strong": _on_refusal(
            _structured_step(models.strong, QAAnswer, ANSWER_PROMPT, name="answer_strong", version=ANSWER_VERSION),
            DECLINED, name="answer_refused",
        ),
        "decline": RunnableLambda(lambda _: DECLINED, name="decline"),
    }


def confidence_gate(min_confidence: float) -> Runnable[dict[str, Any], BotResult]:
    def gate(state: dict[str, Any]) -> BotResult:
        answer: QAAnswer = state["answer"]
        low = state["route"] != "decline" and answer.confidence < min_confidence
        if low:
            note = "Low confidence: verify this answer before relying on it."
            answer = answer.model_copy(update={"caveats": [*answer.caveats, note]})
        return BotResult(
            question=state["question"],
            triage=state["triage"],
            route=state["route"],
            answer=answer,
            low_confidence=low,
        )

    return RunnableLambda(gate, name="confidence_gate")


def build_bot(
    models: BotModels,
    *,
    max_input_tokens: int = 4_000,
    min_confidence: float = 0.6,
) -> Runnable[dict[str, Any], BotResult]:
    """Compose the bot. Input: {"question": str, "history"?: list[BaseMessage]}."""
    routes = answerers(models)

    def dispatch(state: dict[str, Any]) -> Runnable:
        return routes[state["route"]]  # a returned Runnable is invoked with `state`

    return (
        validator(max_input_tokens)
        | RunnablePassthrough.assign(triage=triage_step(models))
        | RunnablePassthrough.assign(
            route=lambda s: choose_route(s["triage"]),
            category=lambda s: s["triage"].category,
        )
        | RunnablePassthrough.assign(answer=RunnableLambda(dispatch, name="dispatch"))
        | confidence_gate(min_confidence)
    ).with_config(run_name="smart_qa_bot")


def build_streaming_answer(models: Sequence[BaseChatModel]) -> Runnable[dict[str, Any], str]:
    """Plain-text answers streamed token by token, for chat UIs. No triage, no schema."""
    chains = [STREAM_PROMPT | model | StrOutputParser() for model in models]
    return with_provider_fallbacks(chains).with_config(
        run_name="smart_qa_bot_stream", metadata={"prompt_version": STREAM_VERSION}
    )
