"""The Multi-Agent Research System (Section 7.6): plan, fan out workers, review, repeat, write.

plan -> research x N (Send) -> review -> [research x gaps] -> write
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.tools import BaseTool, tool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy, Send

from agentbook.llm import TRANSIENT_ERRORS, with_provider_fallbacks
from agentbook.structured import structured_with_repair
from research_team.state import Finding, Plan, Report, Review, TeamState, WorkerTask

PLANNER = ("Split the user's question into at most five independent subquestions that can each be "
           "answered from internal documentation.")
WORKER = ("Answer one subquestion from the internal documents. Search with short keyword queries, then "
          "return a Finding. Cite sources exactly as the search tool prints them. If the documents do not "
          "answer it, say so and set confidence to 0.")
REVIEWER = ("Decide whether the findings answer the original question. If not, list at most three "
            "follow-up subquestions that would close the gaps. Never repeat a subquestion already asked.")
WRITER = ("Write a short report from the findings only. One section per topic, each with its sources. "
          "List questions the findings could not answer as open questions.")


@dataclass(frozen=True)
class TeamModels:
    planner: Sequence[BaseChatModel]
    worker: BaseChatModel
    reviewer: Sequence[BaseChatModel]
    writer: Sequence[BaseChatModel]


def structured(models: Sequence[BaseChatModel], schema: type) -> Any:
    return with_provider_fallbacks([structured_with_repair(m, schema) for m in models])


def findings_text(state: TeamState) -> str:
    return "\n".join(f"- Q: {f.subquestion}\n  A: {f.answer} (confidence {f.confidence:.1f}; {', '.join(f.sources)})"
                     for f in state["findings"]) or "none"


def build_team(models: TeamModels, tools: Sequence[BaseTool], *, max_rounds: int = 2,
               worker_model_calls: int = 4, checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    planner, reviewer, writer = (structured(models.planner, Plan), structured(models.reviewer, Review),
                                 structured(models.writer, Report))
    worker = create_agent(models.worker, tools=list(tools), system_prompt=WORKER, response_format=Finding,
                          middleware=[ModelCallLimitMiddleware(run_limit=worker_model_calls, exit_behavior="end")],
                          name="research_worker")

    def plan(state: TeamState) -> dict[str, Any]:
        result: Plan = planner.invoke([SystemMessage(PLANNER), HumanMessage(state["question"])])
        return {"pending": result.subquestions, "asked": result.subquestions, "rounds": 1}

    def dispatch(state: TeamState) -> list[Send] | str:
        return [Send("research", WorkerTask(subquestion=q)) for q in state["pending"]] or "write"

    def research(task: WorkerTask) -> dict[str, Any]:
        out = worker.invoke({"messages": [HumanMessage(task["subquestion"])]})
        finding = out.get("structured_response")
        if finding is None:  # the worker hit its call limit without an answer: record the gap honestly
            finding = Finding(subquestion=task["subquestion"], answer="No answer within the worker's budget.",
                              sources=[], confidence=0.0)
        return {"findings": [finding.model_copy(update={"subquestion": task["subquestion"]})]}

    def review(state: TeamState) -> dict[str, Any]:
        if state["rounds"] >= max_rounds:
            return {"pending": []}
        verdict: Review = reviewer.invoke([
            SystemMessage(REVIEWER),
            HumanMessage(f"Question: {state['question']}\n\nAlready asked: {state['asked']}\n\n"
                         f"Findings:\n{findings_text(state)}"),
        ])
        new = [] if verdict.sufficient else [g for g in verdict.gaps if g not in state["asked"]]
        return {"pending": new, "asked": new, "rounds": state["rounds"] + (1 if new else 0)}

    def write(state: TeamState) -> dict[str, Any]:
        report: Report = writer.invoke([SystemMessage(WRITER), HumanMessage(
            f"Question: {state['question']}\n\nFindings:\n{findings_text(state)}")])
        return {"report": report}

    transient = RetryPolicy(max_attempts=3, retry_on=TRANSIENT_ERRORS)
    builder = StateGraph(TeamState)
    builder.add_node("plan", plan, retry_policy=transient)
    builder.add_node("research", research, retry_policy=transient)
    builder.add_node("review", review, retry_policy=transient)
    builder.add_node("write", write, retry_policy=transient)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", dispatch, ["research", "write"])
    builder.add_edge("research", "review")  # runs once, after every worker of the superstep
    builder.add_conditional_edges("review", dispatch, ["research", "write"])
    builder.add_edge("write", END)
    return builder.compile(checkpointer=checkpointer, name="research_team")


def new_request(question: str) -> TeamState:
    return {"question": question, "findings": [], "pending": [], "asked": [], "rounds": 0, "report": None}


def research_tool(team: CompiledStateGraph) -> BaseTool:
    """The whole team as one tool, so a chat agent can delegate multi-part research (Section 8.6)."""

    @tool
    def deep_research(question: str) -> str:
        """Research a multi-part question with a planner and parallel workers. Slower and costlier than
        search_docs: use it only when one search cannot answer the question."""
        report: Report = team.invoke(new_request(question))["report"]
        sections = "\n".join(f"- {s.heading}: {s.body} {' '.join(s.sources)}" for s in report.sections)
        return f"{report.title}\n{report.summary}\n{sections}"

    return deep_research
