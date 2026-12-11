"""Section 7.3: agents that hand control to each other with Command, without a central router."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.tools import BaseTool, ToolRuntime, tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command

from agentbook.testing import ScriptedChatModel


def handoff(target: str, description: str) -> BaseTool:
    @tool(f"transfer_to_{target}", description=description)
    def transfer(runtime: ToolRuntime) -> Command:
        """The runtime is injected by the agent; the model never sees this parameter."""
        done = ToolMessage(f"Transferred to {target}.", tool_call_id=runtime.tool_call_id)
        return Command(
            goto=target,
            graph=Command.PARENT,  # navigate in the parent graph, not inside this agent
            update={"messages": [*runtime.state["messages"], done], "active": target},
        )

    return transfer


@tool
def issue_refund(order_id: str, reason: str) -> str:
    """Refund an order. Use only for duplicate or failed charges."""
    return f"refund issued for {order_id}"


class Desk(MessagesState):
    active: str


def call(name: str, args: dict, n: int) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{n}", "type": "tool_call"}])


def build_desk(triage_model: ScriptedChatModel, billing_model: ScriptedChatModel):
    triage = create_agent(triage_model, name="triage", system_prompt="Route the customer to the right team.",
                          tools=[handoff("billing", "Hand billing questions to the billing agent.")])
    billing = create_agent(billing_model, name="billing", system_prompt="Resolve billing problems.",
                           tools=[issue_refund, handoff("triage", "Hand anything that is not billing back.")])
    builder = StateGraph(Desk)
    builder.add_node("triage", triage, destinations=("billing",))
    builder.add_node("billing", billing, destinations=("triage",))
    builder.add_edge(START, "triage")
    return builder.compile(name="service_desk")


if __name__ == "__main__":
    desk = build_desk(
        ScriptedChatModel.of(call("transfer_to_billing", {}, 1)),
        ScriptedChatModel.of(call("issue_refund", {"order_id": "A-1001", "reason": "duplicate charge"}, 2),
                             AIMessage("Done: order A-1001 is refunded.")),
    )
    out = desk.invoke({"messages": [HumanMessage("I was charged twice for order A-1001.")], "active": "triage"})
    print("active agent:", out["active"])
    for m in out["messages"]:
        print(f"  {m.type:<5} {', '.join(c['name'] for c in getattr(m, 'tool_calls', [])) or m.text}")
