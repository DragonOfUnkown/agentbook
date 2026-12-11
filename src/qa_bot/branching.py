"""The Smart Q&A Bot with its dispatch rebuilt as an explicit RunnableBranch (Section 3.3).

Every stage except dispatch is shared with `build_bot` (Listing 2.17).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, get_args

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableBranch, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field

from qa_bot.chain import (
    DECLINED,
    BotModels,
    BotResult,
    Route,
    answerers,
    choose_route,
    confidence_gate,
    triage_step,
    validator,
)
from qa_bot.schemas import QAAnswer

# Reviewed translations, not model output: a refusal is policy text.
DECLINE_TEXT = {
    "en": DECLINED.answer,
    "it": "Non posso aiutarti con questa richiesta qui.",
    "es": "No puedo ayudarte con esa solicitud aquí.",
    "fr": "Je ne peux pas vous aider avec cette demande ici.",
    "ar": "لا يمكنني المساعدة في هذا الطلب هنا.",
}


class BotInput(BaseModel):
    """Declared for schema inspection only: LCEL does not validate inputs against it."""

    question: str
    history: list[BaseMessage] = Field(default_factory=list)


class UnknownRouteError(LookupError):
    """Routing produced a value that no branch handles."""


def route_is(route: Route) -> Callable[[dict[str, Any]], bool]:
    def predicate(state: dict[str, Any]) -> bool:
        return state["route"] == route

    predicate.__name__ = f"route_is_{route}"  # the name each condition carries in traces
    return predicate


def unknown_route(state: dict[str, Any]) -> Any:
    raise UnknownRouteError(f"no branch for route {state['route']!r}")


def localized_decline(state: dict[str, Any]) -> QAAnswer:
    """The decline in the language triage detected; English when no reviewed text exists."""
    text = DECLINE_TEXT.get(state["triage"].language, DECLINE_TEXT["en"])
    return DECLINED.model_copy(update={"answer": text})


def dispatch_branch(models: BotModels) -> Runnable[dict[str, Any], Any]:
    routes = {**answerers(models), "decline": RunnableLambda(localized_decline, name="decline")}
    cases = [(route_is(route), routes[route]) for route in ("decline", "strong", "fast")]
    assert {route for route in get_args(Route)} == set(routes), "every route needs a case"
    return RunnableBranch(*cases, RunnableLambda(unknown_route, name="unknown_route")).with_config(
        run_name="dispatch_branch"
    )


def build_branching_bot(
    models: BotModels,
    *,
    max_input_tokens: int = 4_000,
    min_confidence: float = 0.6,
) -> Runnable[dict[str, Any], BotResult]:
    return (
        validator(max_input_tokens)
        | RunnablePassthrough.assign(triage=triage_step(models))
        | RunnablePassthrough.assign(
            route=lambda s: choose_route(s["triage"]),
            category=lambda s: s["triage"].category,
        )
        | RunnablePassthrough.assign(answer=dispatch_branch(models))
        | confidence_gate(min_confidence)
    ).with_types(input_type=BotInput, output_type=BotResult).with_config(run_name="smart_qa_bot_branching")
