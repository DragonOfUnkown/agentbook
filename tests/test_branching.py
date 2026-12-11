"""The branch-based bot must route exactly like the function-based bot of Chapter 2."""

from __future__ import annotations

import pytest
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler

from agentbook.debugging import walk
from qa_bot import branching
from qa_bot.branching import UnknownRouteError, build_branching_bot
from qa_bot.chain import build_bot
from agentbook.testing import tool_reply
from tests.test_qa_bot import answer, scripted, triage

CASES = [
    ("factual", "simple", "fast"),
    ("how_to", "complex", "strong"),
    ("comparison", "simple", "strong"),
    ("out_of_scope", "simple", "decline"),
]


@pytest.mark.parametrize(("category", "complexity", "route"), CASES)
def test_both_bots_route_identically(category: str, complexity: str, route: str) -> None:
    for build in (build_bot, build_branching_bot):
        models = scripted(triage(category, complexity), fast=[answer()], strong=[answer()])
        assert build(models).invoke({"question": "q?"}).route == route


def test_an_unknown_route_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(branching, "choose_route", lambda _: "bogus")
    models = scripted(triage(), fast=[answer()])
    with pytest.raises(UnknownRouteError, match="bogus"):
        build_branching_bot(models).invoke({"question": "q?"})


def test_conditions_run_in_order_until_one_matches() -> None:
    collector = RunCollectorCallbackHandler()
    models = scripted(triage("how_to", "complex"), strong=[answer()])
    build_branching_bot(models).invoke({"question": "q?"}, {"callbacks": [collector]})
    names = [run.name for root in collector.traced_runs for _, run in walk(root)]
    assert "route_is_decline" in names and "route_is_strong" in names
    assert "route_is_fast" not in names  # never evaluated: the strong case matched first


@pytest.mark.parametrize(("language", "expected"), [("it", "Non posso aiutarti"), ("de", "I can't help")])
def test_declines_speak_the_users_language_when_a_reviewed_text_exists(language: str, expected: str) -> None:
    reply = tool_reply("Triage", {"category": "out_of_scope", "complexity": "simple", "language": language})
    result = build_branching_bot(scripted(reply)).invoke({"question": "Mi dai il numero di un collega?"})
    assert result.route == "decline" and result.answer.answer.startswith(expected)
