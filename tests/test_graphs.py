"""Chapter 6 contracts: cycles and limits, reducers, routing, bounded loops, approvals, checkpoints."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError, InvalidUpdateError
from langgraph.types import Command

from agentbook.sandbox import run_tests
from agentbook.testing import ScriptedChatModel
from examples import ch06_checkpoints, ch06_hitl
from examples.ch06_code_writer import BUGGY, FIXED, SPEC, TESTS, build_code_writer
from examples.ch06_pillars import START_STATE, graph
from examples.ch06_reducers import build, keep_max
from examples.ch06_research_loop import START_STATE as RESEARCH, build_researcher, corpus, planner
from examples.ch06_routing import support
from examples.ch06_workflow import workflow


def test_cycle_runs_until_the_condition_and_the_limit_stops_runaways() -> None:
    assert graph.invoke(START_STATE)["revisions"] == 2
    with pytest.raises(GraphRecursionError):
        graph.invoke(START_STATE, {"recursion_limit": 4})


def test_parallel_writes_need_a_reducer() -> None:
    empty = {"notes": [], "scores": {}, "verdict": ""}
    assert build().invoke(empty)["scores"] == {"risk": 0.2, "quality": 0.9}
    with pytest.raises(InvalidUpdateError):
        build(both_write_verdict=True).invoke(empty)
    assert keep_max({"a": 1.0}, {"a": 0.5, "b": 2.0}) == {"a": 1.0, "b": 2.0}


def test_output_schema_hides_intermediate_keys() -> None:
    out = workflow.invoke({"report": "SEV1 search outage"})
    assert list(out) == ["ticket"] and out["ticket"].severity == "SEV1"


def test_multipath_routing_and_command_escalation() -> None:
    out = support.invoke({"message": "outage and a refund please", "topics": [], "replies": [], "escalated": False})
    assert out["topics"] == ["billing", "technical"] and out["escalated"]


def test_sandbox_reports_pass_fail_and_timeouts() -> None:
    assert run_tests(FIXED, TESTS).passed
    assert not run_tests(BUGGY, TESTS).passed
    slow = run_tests("def chunk(i, s):\n    while True: pass\n", TESTS, timeout_s=2)
    assert slow.timed_out


def test_code_writer_stops_at_the_attempt_budget() -> None:
    always_wrong = ScriptedChatModel(responder=lambda _: f"```python\n{BUGGY}```")
    reviewer = ScriptedChatModel(responder=lambda _: "Off by one.")
    final = build_code_writer(always_wrong, reviewer, max_attempts=2).invoke(
        {"spec": SPEC, "tests": TESTS, "code": "", "attempts": 0, "result": None, "feedback": []}
    )
    assert final["attempts"] == 2 and not final["result"].passed and len(final["feedback"]) == 1


def test_research_loop_respects_round_and_token_limits() -> None:
    writer = ScriptedChatModel(responder=lambda _: "answer")
    assert build_researcher(planner(), writer, corpus, max_rounds=1).invoke(RESEARCH)["stop_reason"] == "round limit"
    tight = build_researcher(planner(), writer, corpus, token_budget=50).invoke(RESEARCH)
    assert tight["stop_reason"] == "token budget" and tight["rounds"] == 1


def test_approval_gate_pauses_and_resumes_each_decision() -> None:
    app = ch06_hitl.build(InMemorySaver())
    for name, reply, executed in [("a", {"decision": "approve"}, True), ("r", {"decision": "reject"}, False)]:
        cfg = ch06_hitl.thread(name)
        assert app.invoke(ch06_hitl.NEW, cfg, version="v2").interrupts
        assert bool(app.invoke(Command(resume=reply), cfg)["result"]) is executed


def test_resume_after_a_crash_does_not_rerun_finished_nodes(tmp_path: Path) -> None:
    ch06_checkpoints.failures["publish"] = 1
    app = ch06_checkpoints.build(InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}}
    with pytest.raises(ConnectionError):
        app.invoke({"value": 0, "steps": []}, cfg)
    assert app.invoke(None, cfg)["steps"] == ["load", "double -> 20", "publish 20"]


@pytest.mark.skipif(not os.environ.get("AGENTBOOK_POSTGRES_URL"), reason="set AGENTBOOK_POSTGRES_URL")
def test_postgres_checkpointer_round_trip() -> None:
    from langgraph.checkpoint.postgres import PostgresSaver

    ch06_checkpoints.failures["publish"] = 0
    with PostgresSaver.from_conn_string(os.environ["AGENTBOOK_POSTGRES_URL"]) as saver:
        saver.setup()
        app = ch06_checkpoints.build(saver)
        cfg = {"configurable": {"thread_id": f"pytest-{os.getpid()}"}}
        app.invoke({"value": 0, "steps": []}, cfg)
        assert app.get_state(cfg).values["value"] == 20
