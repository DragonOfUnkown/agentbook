"""Chapter 7 contracts: tools that fail well, the topologies, and the research team end to end."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agentbook.testing import ScriptedChatModel, tool_reply
from agentbook.tools import TicketArgs, TicketDesk, search_tool
from examples import ch07_team_trace as trace
from examples.ch07_blackboard import Entry, board_app, merge_board
from examples.ch07_handoffs import build_desk
from examples.ch07_map_reduce import brief
from examples.ch07_react import TICKET, agent, call
from examples.ch07_supervisor import build_team as build_supervised, route
from research_team import cli
from research_team.graph import TeamModels, build_team, new_request
from research_team.state import Finding, merge_findings

ASK = {"messages": [HumanMessage("Checkout is slow. Open a ticket.")]}


def test_ticket_creation_is_idempotent() -> None:
    desk = TicketDesk()
    args = TicketArgs(**TICKET)
    assert desk.create(args) == desk.create(args) and len(desk.tickets) == 1


def test_a_transient_failure_is_retried_and_an_outage_is_reported() -> None:
    model = ScriptedChatModel.of(call("create_ticket", TICKET, 1), AIMessage("ok"))
    out = agent(model, TicketDesk(failures=1)).invoke(ASK)
    assert out["messages"][2].text.startswith("INC-")
    model = ScriptedChatModel.of(call("create_ticket", TICKET, 1), AIMessage("down"))
    out = agent(model, TicketDesk(failures=9)).invoke(ASK)
    assert out["messages"][2].status == "error" and "temporarily unavailable" in out["messages"][2].text


def test_invalid_arguments_go_back_to_the_model() -> None:
    model = ScriptedChatModel.of(call("create_ticket", {**TICKET, "title": "slow"}, 1), AIMessage("fixed"))
    out = agent(model, TicketDesk()).invoke(ASK)
    assert out["messages"][2].status == "error" and "at least 10 characters" in out["messages"][2].text


def test_the_model_call_limit_ends_a_runaway_loop() -> None:
    looping = ScriptedChatModel(responder=lambda msgs: call("search_docs", {"query": "x"}, len(msgs)))
    out = agent(looping, TicketDesk()).invoke(ASK)
    assert out["messages"][-1].text.startswith("Model call limits exceeded")


def test_supervisor_finishes_and_respects_its_turn_budget() -> None:
    boss = ScriptedChatModel(responder=lambda _: route("writer"))  # never says FINISH
    writer = ScriptedChatModel(responder=lambda _: AIMessage("draft"))
    team = build_supervised(boss, ScriptedChatModel.of(), writer, max_turns=3)
    out = team.invoke({"messages": [HumanMessage("q")], "turns": 0})
    assert out["turns"] == 3 and [m.name for m in out["messages"][1:]] == ["writer"] * 3


def test_handoff_moves_control_to_billing() -> None:
    desk = build_desk(ScriptedChatModel.of(call("transfer_to_billing", {}, 1)),
                      ScriptedChatModel.of(AIMessage("refunded")))
    out = desk.invoke({"messages": [HumanMessage("charged twice")], "active": "triage"})
    assert out["active"] == "billing" and out["messages"][-1].text == "refunded"


def test_map_reduce_runs_every_worker_in_one_superstep() -> None:
    events = list(brief.stream({"question": "", "topics": [], "findings": [], "summary": ""}, stream_mode="debug"))
    steps = {e["step"] for e in events if e["type"] == "task" and e["payload"]["name"] == "research"}
    assert len(steps) == 1


def test_blackboard_converges_and_ignores_stale_writes() -> None:
    final = board_app.invoke({"board": {}, "log": [], "rounds": 0})
    assert all(e.status == "accepted" for e in final["board"].values())
    stale = Entry(text="old", author="x", version=1, status="draft")
    assert merge_board(final["board"], {"audit logs": stale})["audit logs"].text == "audit logs: 400 days"


def test_findings_reducer_keeps_the_more_confident_answer() -> None:
    weak = Finding(subquestion="q", answer="maybe", sources=[], confidence=0.2)
    strong = Finding(subquestion="q", answer="yes", sources=["s"], confidence=0.9)
    assert merge_findings([strong], [weak]) == [strong]
    assert merge_findings([weak], [strong]) == [strong]


def test_research_team_end_to_end() -> None:
    final = build_team(trace.models(), [search_tool([trace.DATA])]).invoke(new_request(trace.QUESTION))
    assert final["rounds"] == 2 and len(final["asked"]) == 3 and len(final["report"].sections) == 3
    assert all(f.sources for f in final["findings"])


def test_a_worker_out_of_budget_leaves_a_zero_confidence_finding() -> None:
    m = trace.models()
    stuck = ScriptedChatModel(responder=lambda msgs: call("search_docs", {"query": "x"}, len(msgs)))
    models = TeamModels(planner=m.planner, worker=stuck, reviewer=m.reviewer, writer=m.writer)
    final = build_team(models, [search_tool([trace.DATA])], max_rounds=1).invoke(new_request(trace.QUESTION))
    assert {f.confidence for f in final["findings"]} == {0.0}


def test_cli_prints_the_report(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "default_models", trace.models)
    assert cli.main([trace.QUESTION, "--docs", str(trace.DATA)]) == 0
    assert json.loads(capsys.readouterr().out)["title"] == "On-call essentials"
