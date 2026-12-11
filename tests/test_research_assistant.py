"""The AI Research Assistant end to end, offline: answers, follow-ups, sessions, the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentbook.offline import HashEmbeddings
from agentbook.testing import ScriptedChatModel
from examples.ch05_assistant_trace import fast_reply, strong_reply
from research_assistant import cli
from research_assistant.graph import AssistantModels, ask, build_assistant, checkpointer
from research_assistant.indexing import build_index, open_retriever

DATA = Path(__file__).parents[1] / "examples" / "data"


@pytest.fixture
def index(tmp_path: Path) -> Path:
    build_index([DATA], tmp_path, HashEmbeddings())
    return tmp_path


def models() -> AssistantModels:
    return AssistantModels(fast=[ScriptedChatModel(responder=fast_reply)],
                           strong=[ScriptedChatModel(responder=strong_reply)])


def assistant(index: Path, m: AssistantModels):
    embeddings = HashEmbeddings()
    return build_assistant(open_retriever(index, embeddings), embeddings, m, checkpointer(index / "s.sqlite"))


def test_answer_cites_the_retention_section(index: Path) -> None:
    result = ask(assistant(index, models()), "How long are audit logs kept?", session="s")
    assert result.grounded and "400 days" in result.answer
    assert [s.locator for s in result.sources] == ["Northwind platform handbook > Data retention"]
    assert result.queries[0] == "How long are audit logs kept?" and len(result.queries) == 4


def test_follow_up_is_condensed_from_the_session(index: Path) -> None:
    app = assistant(index, models())
    ask(app, "How long are audit logs kept?", session="s")
    result = ask(app, "And traces?", session="s")
    assert result.standalone_question == "How long are traces kept?" and "14 days" in result.answer


def test_sessions_persist_and_stay_apart(index: Path) -> None:
    ask(assistant(index, models()), "How long are audit logs kept?", session="a")
    restarted = assistant(index, models())
    assert ask(restarted, "And traces?", session="a").standalone_question == "How long are traces kept?"
    assert ask(restarted, "How long are audit logs kept?", session="b").standalone_question.startswith("How long")
    assert len(restarted.get_state({"configurable": {"thread_id": "b"}}).values["messages"]) == 2


def test_off_topic_questions_never_reach_the_strong_model(index: Path) -> None:
    m = models()
    result = ask(assistant(index, m), "What is the best pizza in Naples?", session="s")
    assert not result.grounded and m.strong[0].received == []


def test_cli_index_then_ask(index: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "default_embeddings", HashEmbeddings)
    monkeypatch.setattr(cli, "default_models", models)
    assert cli.main(["--index", str(index), "ask", "How long are audit logs kept?"]) == 0
    assert json.loads(capsys.readouterr().out)["grounded"] is True
