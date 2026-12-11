"""Section 3.4: inspect, time and debug the branch-based bot without a network."""

from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage

from agentbook.debugging import Recorder, event_log, explain
from agentbook.testing import FailingChatModel, ScriptedChatModel, tool_reply
from qa_bot.branching import build_branching_bot
from qa_bot.chain import BotModels, build_streaming_answer


def triage(category: str, complexity: str) -> AIMessage:
    return tool_reply("Triage", {"category": category, "complexity": complexity, "language": "en"})


ANSWER = {"answer": "Use a saga.", "key_points": [], "confidence": 0.8, "caveats": [], "follow_up_questions": []}

healthy = BotModels(
    triage=[ScriptedChatModel.of(triage("how_to", "complex"))],
    fast=[ScriptedChatModel.of()],
    strong=[ScriptedChatModel.of(tool_reply("QAAnswer", ANSWER))],
)
broken = BotModels(  # a non-transient error: no fallback applies, so the request fails
    triage=[ScriptedChatModel.of(triage("how_to", "complex"))],
    fast=[ScriptedChatModel.of()],
    strong=[FailingChatModel(error=ValueError("400: schema rejected by provider"))],
)

if __name__ == "__main__":
    question = {"question": "How do I keep two services consistent?"}
    print(explain(build_branching_bot(healthy)), end="\n\n")

    recorder = Recorder()
    build_branching_bot(healthy).invoke(question, {"callbacks": [recorder]})
    print(recorder.render(min_ms=1.0), end="\n\n")
    for step in recorder.slowest(3, run_type="chain"):
        print(f"slow: {step.ms:6.1f} ms  {' > '.join(step.path[-3:])}")

    recorder = Recorder()
    try:
        build_branching_bot(broken).invoke(question, {"callbacks": [recorder]})
    except ValueError as error:
        print(f"\nfailed: {error}")
    for cause in recorder.root_causes():
        print("root cause:", " > ".join(cause.path))

    async def show_stream() -> None:
        stream = build_streaming_answer([ScriptedChatModel.of("Two phases. Then commit.")])
        async for line in event_log(stream, {"question": "2PC?"}, include_types=["chat_model"]):
            print(line)

    print()
    asyncio.run(show_stream())
