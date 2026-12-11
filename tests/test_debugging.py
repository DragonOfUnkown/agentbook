"""The debugging kit: run trees, slowest steps, root causes and schema summaries."""

from __future__ import annotations

import pytest

from agentbook.debugging import Recorder, debug_logging, event_log, explain
from examples.ch03_debugging import broken, healthy
from qa_bot.branching import build_branching_bot

QUESTION = {"question": "How do I keep two services consistent?"}


def test_recorder_keeps_the_whole_tree() -> None:
    recorder = Recorder()
    build_branching_bot(healthy).invoke(QUESTION, {"callbacks": [recorder]})
    paths = [step.path for step in recorder.steps()]
    assert paths[0] == ("smart_qa_bot_branching",)
    assert any(path[-1] == "answer_strong" and "dispatch_branch" in path for path in paths)


def test_root_cause_is_the_innermost_failure() -> None:
    recorder = Recorder()
    with pytest.raises(ValueError):
        build_branching_bot(broken).invoke(QUESTION, {"callbacks": [recorder]})
    (cause,) = recorder.root_causes()
    assert cause.run_type == "llm" and "schema rejected" in (cause.error or "")
    assert "answer_strong" in cause.path


def test_explain_reads_schemas_without_running() -> None:
    summary = explain(build_branching_bot(healthy))
    assert "question" in summary and "BotResult" in summary


def test_debug_logging_restores_the_previous_setting() -> None:
    from langchain_core.globals import get_debug

    with debug_logging():
        assert get_debug()
    assert not get_debug()


async def test_event_log_shows_token_chunks() -> None:
    from agentbook.testing import ScriptedChatModel
    from qa_bot.chain import build_streaming_answer

    stream = build_streaming_answer([ScriptedChatModel.of("One. Two.")])
    lines = [line async for line in event_log(stream, {"question": "?"}, include_types=["chat_model"])]
    assert lines[0].startswith("on_chat_model_start") and any("on_chat_model_stream" in l for l in lines)
