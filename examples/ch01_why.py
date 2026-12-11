"""Section 1.2: one tool loop written by hand, then run on the LangGraph runtime."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.messages import AIMessage, AnyMessage, HumanMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agentbook.testing import ScriptedChatModel

CAPITALS = {"canada": "Ottawa", "australia": "Canberra"}


@tool
def lookup_capital(country: str) -> str:
    """Return the capital city of a country."""
    return CAPITALS.get(country.lower(), "unknown")


def scripted_model() -> ScriptedChatModel:
    return ScriptedChatModel.of(
        AIMessage("", tool_calls=[{"name": "lookup_capital", "args": {"country": "Canada"},
                                   "id": "call_1", "type": "tool_call"}]),
        AIMessage("The capital of Canada is Ottawa."),
    )


def hand_rolled(question: str, max_steps: int = 5) -> list[AnyMessage]:
    """The loop every agent framework hides. State lives in a local list and dies with it."""
    model = scripted_model().bind_tools([lookup_capital])
    tools = {lookup_capital.name: lookup_capital}
    messages: list[AnyMessage] = [HumanMessage(question)]
    for _ in range(max_steps):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return messages
        messages.extend(tools[call["name"]].invoke(call) for call in reply.tool_calls)
    raise RuntimeError("step budget exhausted")


def on_the_runtime(question: str) -> None:
    """Same loop as a compiled graph: checkpointed, inspectable and resumable per thread."""
    agent = create_agent(scripted_model(), tools=[lookup_capital], checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "user-42"}}
    result = agent.invoke({"messages": [HumanMessage(question)]}, config)
    print("answer:", result["messages"][-1].text)

    snapshot = agent.get_state(config)  # what a crash-recovered worker would resume from
    print("checkpointed messages:", [m.type for m in snapshot.values["messages"]])
    print("checkpoints written:", len(list(agent.get_state_history(config))))
    print("graph nodes:", [n for n in agent.get_graph().nodes if not n.startswith("__")])


if __name__ == "__main__":
    print([m.type for m in hand_rolled("What is the capital of Canada?")])
    on_the_runtime("What is the capital of Canada?")
