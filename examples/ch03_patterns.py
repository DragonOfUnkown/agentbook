"""Section 3.1: sequential, parallel and conditional flows in one incident pipeline."""

from __future__ import annotations

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)

from agentbook.testing import ScriptedChatModel


def reply(messages: list[BaseMessage]) -> str:
    """One scripted model plays every role, answering from the instruction it receives."""
    instruction, report = messages[0].text, messages[-1].text.lower()
    if "severity" in instruction:
        return "HIGH " if "outage" in report else ("Medium" if "slow" in report else "low")
    if "team" in instruction:
        return "payments" if "checkout" in report else "platform"
    return report.split(".")[0].capitalize() + "."


model = ScriptedChatModel(responder=reply)


def step(instruction: str, name: str) -> Runnable[dict[str, str], str]:
    prompt = ChatPromptTemplate.from_messages([("system", instruction), ("human", "{report}")])
    return (prompt | model | StrOutputParser()).with_config(run_name=name)


summarize = step("Summarize the incident report in one sentence.", "summarize")
severity = step("Classify severity as high, medium or low. Reply with one word.", "severity")
owner = step("Name the owning team. Reply with one word.", "owner")

# Sequential: each step's output is the next step's input.
normalize = RunnableLambda(lambda text: text.strip().lower(), name="normalize")
classify = severity | normalize

# Parallel: every branch receives the same input; the output is a dict keyed by branch.
analyze = RunnableParallel(summary=summarize, severity=classify, owner=owner)

# Conditional: predicates run in order, the first true one wins, the last runnable is the default.
act = RunnableBranch(
    (lambda s: s["severity"] == "high", RunnableLambda(lambda s: f"page {s['owner']} on-call", name="page")),
    (lambda s: s["severity"] == "medium", RunnableLambda(lambda s: f"ticket for {s['owner']}", name="ticket")),
    RunnableLambda(lambda s: "log only", name="log"),
)

pipeline = (analyze | RunnablePassthrough.assign(action=act)).with_config(run_name="incident_pipeline")

if __name__ == "__main__":
    reports = [
        "Checkout outage in eu-west. Card payments failing since 09:12.",
        "Dashboard slow to load for some users. No errors reported.",
        "Typo on the status page footer.",
    ]
    for result in pipeline.batch([{"report": r} for r in reports]):
        print(result)
    print("input:", pipeline.input_schema.model_json_schema()["required"])
    print("steps:", [step.get_name() for step in pipeline.steps])
