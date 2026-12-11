"""Sections 7.1 and 7.2: a ReAct agent with limits, robust tools, retries and an outage it survives."""

from __future__ import annotations

import os
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from agentbook.testing import ScriptedChatModel
from agentbook.tools import TicketDesk, resilient_tool_middleware, search_tool, ticket_tool

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root
SYSTEM = "You are the on-call assistant. Search the docs before acting. Open at most one ticket."


def call(name: str, args: dict, n: int) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{n}", "type": "tool_call"}])


TICKET = {"service": "payments", "severity": "SEV2", "title": "Checkout latency above 9 s for 20% of users",
          "idempotency_key": "chat-42-turn-3"}


def agent(model: ScriptedChatModel, desk: TicketDesk):
    return create_agent(
        model,
        tools=[search_tool([DATA]), ticket_tool(desk)],
        system_prompt=SYSTEM,
        middleware=[
            ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),  # the loop's hard stop
            ToolCallLimitMiddleware(tool_name="create_ticket", run_limit=1),
            *resilient_tool_middleware(initial_delay=0.01),
        ],
    )


def show(messages: list[AnyMessage]) -> None:
    for m in messages:
        detail = ", ".join(c["name"] for c in getattr(m, "tool_calls", [])) or m.text.splitlines()[0][:72]
        print(f"  {m.type:<6} {detail}")


if __name__ == "__main__":
    question = HumanMessage("Checkout is slow for many users. What severity is this, and open a ticket.")
    model = ScriptedChatModel.of(
        call("search_docs", {"query": "severity levels degraded service"}, 1),
        call("create_ticket", TICKET, 2),
        AIMessage("This is a SEV2 (degraded service for a subset of customers). Ticket opened."),
    )
    desk = TicketDesk(failures=1)  # the first create fails with a 503; the retry succeeds
    result = agent(model, desk).invoke({"messages": [question]})
    show(result["messages"])
    print("tickets:", desk.tickets)

    down = TicketDesk(failures=5)  # a real outage: retries run out, the model is told, the run ends cleanly
    model = ScriptedChatModel.of(call("create_ticket", TICKET, 1), AIMessage("The ticket system is down."))
    result = agent(model, down).invoke({"messages": [question]})
    print("outage:", result["messages"][2].text)

    sloppy = ScriptedChatModel.of(call("create_ticket", {**TICKET, "severity": "SEV9"}, 1), AIMessage("Fixed."))
    result = agent(sloppy, TicketDesk()).invoke({"messages": [question]})
    print("bad arguments:", result["messages"][2].text.splitlines()[1].strip())

    looping = ScriptedChatModel(responder=lambda msgs: call("search_docs", {"query": "again"}, len(msgs)))
    result = agent(looping, TicketDesk()).invoke({"messages": [question]})
    print("runaway loop:", result["messages"][-1].text)
