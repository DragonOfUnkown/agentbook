from __future__ import annotations

import json
from collections.abc import Sequence

import pytest
from langchain_core.exceptions import ModelRefusalError
from langchain_core.messages import AIMessage, BaseMessage

from agentbook.testing import FailingChatModel, ScriptedChatModel, tool_reply
from qa_bot import cli
from qa_bot.chain import DECLINED, BotModels, InputTooLargeError, build_bot, build_streaming_answer


def triage(category: str = "factual", complexity: str = "simple") -> AIMessage:
    return tool_reply("Triage", {"category": category, "complexity": complexity, "language": "en"})


def answer(text: str = "Paris.", confidence: float = 0.9) -> AIMessage:
    return tool_reply(
        "QAAnswer",
        {"answer": text, "key_points": [], "confidence": confidence, "caveats": [], "follow_up_questions": []},
    )


def scripted(triage_reply: AIMessage, fast: Sequence[AIMessage] = (), strong: Sequence[AIMessage] = ()) -> BotModels:
    return BotModels(
        triage=[ScriptedChatModel.of(triage_reply)],
        fast=[ScriptedChatModel.of(*fast)],
        strong=[ScriptedChatModel.of(*strong)],
    )


def test_simple_question_takes_the_fast_route() -> None:
    models = scripted(triage(), fast=[answer()])
    result = build_bot(models).invoke({"question": "What is the capital of France?"})
    assert (result.route, result.answer.answer, result.low_confidence) == ("fast", "Paris.", False)
    assert models.strong[0].received == []


def test_complex_question_takes_the_strong_route() -> None:
    models = scripted(triage("how_to", "complex"), strong=[answer("Use a saga.")])
    result = build_bot(models).invoke({"question": "How do I keep two services consistent?"})
    assert result.route == "strong"
    assert models.fast[0].received == []


def test_out_of_scope_is_declined_without_an_answer_call() -> None:
    models = scripted(triage("out_of_scope"))
    result = build_bot(models).invoke({"question": "What's Tesla trading at right now?"})
    assert result.route == "decline"
    assert models.fast[0].received == [] and models.strong[0].received == []


def test_answer_prompt_carries_the_category() -> None:
    models = scripted(triage("factual"), fast=[answer()])
    build_bot(models).invoke({"question": "What is the capital of France?"})
    assert models.fast[0].received[0][-1].content.startswith("[category: factual]")


def test_low_confidence_answers_are_flagged() -> None:
    models = scripted(triage(), fast=[answer("Probably 1912.", confidence=0.3)])
    result = build_bot(models).invoke({"question": "When was the bridge finished?"})
    assert result.low_confidence
    assert result.answer.caveats[-1].startswith("Low confidence")


def test_input_budget_is_enforced_before_any_model_call() -> None:
    models = scripted(triage(), fast=[answer()])
    with pytest.raises(InputTooLargeError):
        build_bot(models, max_input_tokens=20).invoke({"question": "word " * 200})
    assert models.triage[0].received == []


def test_provider_outage_falls_back_to_the_second_model() -> None:
    models = BotModels(
        triage=[FailingChatModel(), ScriptedChatModel.of(triage())],
        fast=[ScriptedChatModel.of(answer())],
        strong=[ScriptedChatModel.of()],
    )
    assert build_bot(models).invoke({"question": "Capital of France?"}).route == "fast"


def test_a_refusal_becomes_a_polite_decline() -> None:
    models = BotModels(
        triage=[ScriptedChatModel.of(triage())],
        fast=[FailingChatModel(error=ModelRefusalError())],
        strong=[ScriptedChatModel.of()],
    )
    result = build_bot(models).invoke({"question": "Explain something the model won't."})
    assert result.answer == DECLINED


async def test_async_invocation() -> None:
    models = scripted(triage(), fast=[answer()])
    result = await build_bot(models).ainvoke({"question": "Capital of France?"})
    assert result.answer.answer == "Paris."


def test_batch_keeps_input_order_under_concurrency() -> None:
    def always_factual(messages: list[BaseMessage]) -> AIMessage:
        return triage()

    def echo_answer(messages: list[BaseMessage]) -> AIMessage:
        question = messages[-1].content.splitlines()[-1]
        return answer(f"answer to {question}")

    models = BotModels(
        triage=[ScriptedChatModel(responder=always_factual)],
        fast=[ScriptedChatModel(responder=echo_answer)],
        strong=[ScriptedChatModel(responder=echo_answer)],
    )
    questions = [f"q{i}" for i in range(8)]
    results = build_bot(models).batch([{"question": q} for q in questions], {"max_concurrency": 4})
    assert [r.answer.answer for r in results] == [f"answer to {q}" for q in questions]


def test_cli_ask_prints_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "default_models", lambda: scripted(triage(), fast=[answer()]))
    assert cli.main(["ask", "What is the capital of France?"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["route"] == "fast" and out["answer"]["answer"] == "Paris."


def test_streaming_answer_yields_incremental_chunks() -> None:
    stream = build_streaming_answer([ScriptedChatModel.of("Paris is the capital of France.")])
    chunks = list(stream.stream({"question": "Capital of France?"}))
    assert len(chunks) > 1 and "".join(chunks) == "Paris is the capital of France."
