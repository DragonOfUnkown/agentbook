from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from qa_bot.prompts import ANSWER_PROMPT, TRIAGE_PROMPT


def test_variables_are_the_prompt_contract() -> None:
    assert set(TRIAGE_PROMPT.input_variables) == {"question"}
    assert set(ANSWER_PROMPT.input_variables) == {"category", "question"}
    assert ANSWER_PROMPT.optional_variables == ["history"]


def test_system_prefix_is_identical_across_requests() -> None:
    first = ANSWER_PROMPT.invoke({"category": "factual", "question": "Q1"}).to_messages()
    second = ANSWER_PROMPT.invoke(
        {"category": "opinion", "question": "Q2", "history": [HumanMessage("hi"), AIMessage("hello")]}
    ).to_messages()
    assert first[0] == second[0]  # byte-identical prefix: eligible for prompt caching


def test_braces_in_user_input_are_data_not_template() -> None:
    messages = TRIAGE_PROMPT.invoke({"question": "What does {x} mean in an f-string?"}).to_messages()
    assert messages[-1].content == "What does {x} mean in an f-string?"
