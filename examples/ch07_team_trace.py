"""Section 7.6: one request through the Multi-Agent Research System, offline, superstep by superstep."""

from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from agentbook.testing import ScriptedChatModel, tool_reply
from agentbook.tools import search_tool
from research_team.graph import TeamModels, build_team, new_request

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
QUESTION = "What should a new on-call engineer know about paging and rollbacks?"
KNOWLEDGE = {  # subquestion keyword -> (search query, what the documents say)
    "paged": ("paging policy SEV2 alert", "The primary on-call engineer is paged for every SEV1 and SEV2 alert."),
    "rollback": ("rollback error rate release", "Roll back when the error rate rises above 2% within 30 "
                                                "minutes of a release; diagnose afterwards."),
    "acknowledged": ("page acknowledged escalates", "A page must be acknowledged within 5 minutes; after 10 "
                                                    "minutes it escalates to the secondary."),
}


def worker_reply(messages: list[BaseMessage]) -> AIMessage:
    """Search first, then answer from the first source the search printed."""
    subquestion = next(m.text for m in messages if m.type == "human")
    key = next(k for k in KNOWLEDGE if k in subquestion.lower())
    query, answer = KNOWLEDGE[key]
    if not isinstance(messages[-1], ToolMessage):
        return AIMessage("", tool_calls=[{"name": "search_docs", "args": {"query": query},
                                          "id": f"s_{key}", "type": "tool_call"}])
    source = re.search(r"\[([^\]]+)\]", messages[-1].text).group(1)
    return tool_reply("Finding", {"subquestion": subquestion, "answer": answer, "sources": [source],
                                  "confidence": 0.9})


def writer_reply(messages: list[BaseMessage]) -> AIMessage:
    findings = re.findall(r"A: (.+?) \(confidence [\d.]+; (.+?)\)", messages[-1].text)
    return tool_reply("Report", {
        "title": "On-call essentials",
        "summary": "Pages go to the primary for SEV1 and SEV2, must be acknowledged within 5 minutes, "
                   "and a bad release is rolled back first and diagnosed later.",
        "sections": [{"heading": f"Finding {n}", "body": answer, "sources": [src]}
                     for n, (answer, src) in enumerate(findings, start=1)],
        "open_questions": [],
    })


def models() -> TeamModels:
    return TeamModels(
        planner=[ScriptedChatModel.of(tool_reply("Plan", {"subquestions": [
            "Who is paged for SEV1 and SEV2 alerts?", "When is a rollback required?"]}))],
        worker=ScriptedChatModel(responder=worker_reply),
        reviewer=[ScriptedChatModel.of(tool_reply("Review", {
            "sufficient": False, "gaps": ["How quickly must a page be acknowledged?"]}))],
        writer=[ScriptedChatModel(responder=writer_reply)],
    )


if __name__ == "__main__":
    team = build_team(models(), [search_tool([DATA])], max_rounds=2)
    for update in team.stream(new_request(QUESTION), stream_mode="updates"):
        for node, values in update.items():
            detail = (values.get("pending") or [f.subquestion for f in values.get("findings", [])]
                      or ([values["report"].title] if values.get("report") else []))
            print(f"{node:<9} {detail}")
    final = build_team(models(), [search_tool([DATA])], max_rounds=2).invoke(new_request(QUESTION))
    report = final["report"]
    print(f"\n{report.title}: {report.summary}")
    for section in report.sections:
        print(f"- {section.body} [{section.sources[0]}]")
    print("rounds:", final["rounds"], "| subquestions asked:", len(final["asked"]))
