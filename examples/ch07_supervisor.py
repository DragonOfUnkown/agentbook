"""Section 7.3: a supervisor routes between specialist agents; only their conclusions are shared."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from agentbook.structured import structured_with_repair
from agentbook.testing import ScriptedChatModel, tool_reply
from agentbook.tools import search_tool

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
SUPERVISOR = ("You manage a researcher and a writer. Send research questions to the researcher, "
              "send drafting to the writer, and answer FINISH when the user has a complete answer.")


class Route(BaseModel):
    next: Literal["researcher", "writer", "FINISH"] = Field(description="Who acts next.")
    reason: str = Field(description="One sentence, for the trace.")


class TeamState(MessagesState):
    turns: int


def build_team(boss: BaseChatModel, researcher_model: BaseChatModel, writer_model: BaseChatModel, *,
               max_turns: int = 6) -> CompiledStateGraph:
    researcher = create_agent(researcher_model, tools=[search_tool([DATA])], name="researcher",
                              system_prompt="Find facts in the docs and report them with their sources.")
    writer = create_agent(writer_model, tools=[], name="writer",
                          system_prompt="Write the final answer for the user from the research so far.")
    decide = structured_with_repair(boss, Route)

    def supervisor(state: TeamState) -> Command[Literal["researcher", "writer", "__end__"]]:
        if state["turns"] >= max_turns:  # the budget, not the model, guarantees termination
            return Command(goto=END)
        route = decide.invoke([SystemMessage(SUPERVISOR), *state["messages"]])
        return Command(goto=END if route.next == "FINISH" else route.next, update={"turns": state["turns"] + 1})

    def worker(agent: CompiledStateGraph, name: str):
        def run(state: TeamState) -> Command[Literal["supervisor"]]:
            result = agent.invoke({"messages": state["messages"]})
            # Message passing: the worker's tool calls stay in its own run; only its conclusion is shared.
            return Command(goto="supervisor", update={"messages": [AIMessage(result["messages"][-1].text, name=name)]})

        return run

    builder = StateGraph(TeamState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("researcher", worker(researcher, "researcher"))
    builder.add_node("writer", worker(writer, "writer"))
    builder.add_edge(START, "supervisor")
    return builder.compile(name="supervised_team")


def route(next_: str) -> AIMessage:
    return tool_reply("Route", {"next": next_, "reason": f"{next_} is needed"})


if __name__ == "__main__":
    search = AIMessage("", tool_calls=[{"name": "search_docs", "args": {"query": "audit logs retention"},
                                        "id": "c1", "type": "tool_call"}])
    team = build_team(
        ScriptedChatModel.of(route("researcher"), route("writer"), route("FINISH")),
        ScriptedChatModel.of(search, AIMessage("Audit logs are kept for 400 days (handbook, Data retention).")),
        ScriptedChatModel.of(AIMessage("Northwind keeps audit logs for 400 days.")),
    )
    final = team.invoke({"messages": [HumanMessage("How long do we keep audit logs?")], "turns": 0})
    for m in final["messages"]:
        print(f"{m.name or m.type:<11} {m.text}")
    print("supervisor turns:", final["turns"])
