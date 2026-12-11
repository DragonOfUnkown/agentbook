from __future__ import annotations

import pytest
from langchain_core.exceptions import ModelRefusalError
from langchain_core.messages import ToolMessage
from pydantic import BaseModel, Field

from agentbook.structured import StructuredOutputError, structured_with_repair
from agentbook.testing import FailingChatModel, ScriptedChatModel, tool_reply


class Verdict(BaseModel):
    label: str = Field(description="spam or ham")
    score: float = Field(description="probability of spam, 0.0 to 1.0")


def test_parses_a_tool_call_payload() -> None:
    model = ScriptedChatModel.of(tool_reply("Verdict", {"label": "spam", "score": 0.9}))
    assert structured_with_repair(model, Verdict).invoke("classify") == Verdict(label="spam", score=0.9)


def test_repairs_once_by_showing_the_model_its_error() -> None:
    model = ScriptedChatModel.of(
        tool_reply("Verdict", {"label": "spam"}),  # missing `score`
        tool_reply("Verdict", {"label": "spam", "score": 0.7}),
    )
    assert structured_with_repair(model, Verdict).invoke("classify").score == 0.7
    feedback = model.received[1][-1]
    assert isinstance(feedback, ToolMessage) and feedback.status == "error"
    assert "score" in feedback.content


def test_business_rule_violations_are_repaired_too() -> None:
    def score_is_probability(v: Verdict) -> None:
        if not 0.0 <= v.score <= 1.0:
            raise ValueError("score must be between 0 and 1")

    model = ScriptedChatModel.of(
        tool_reply("Verdict", {"label": "spam", "score": 7}),
        tool_reply("Verdict", {"label": "spam", "score": 0.7}),
    )
    chain = structured_with_repair(model, Verdict, check=score_is_probability)
    assert chain.invoke("classify").score == 0.7


def test_gives_up_after_the_repair_budget() -> None:
    model = ScriptedChatModel.of(tool_reply("Verdict", {}), tool_reply("Verdict", {}))
    with pytest.raises(StructuredOutputError) as info:
        structured_with_repair(model, Verdict, max_repairs=1).invoke("classify")
    assert info.value.attempts == 2


def test_refusals_propagate_without_repair() -> None:
    model = FailingChatModel(error=ModelRefusalError())
    with pytest.raises(ModelRefusalError):
        structured_with_repair(model, Verdict, max_repairs=3).invoke("classify")
    assert model.calls == 1


async def test_async_path_matches_sync() -> None:
    model = ScriptedChatModel.of(tool_reply("Verdict", {"label": "ham", "score": 0.1}))
    assert (await structured_with_repair(model, Verdict).ainvoke("classify")).label == "ham"
