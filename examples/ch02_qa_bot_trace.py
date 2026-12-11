"""Section 2.6: one Smart Q&A Bot request, traced and priced, with scripted models."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage

from agentbook.pricing import CostTracker
from agentbook.testing import FailingChatModel, ScriptedChatModel, tool_reply
from agentbook.tracing import TraceTreeHandler
from qa_bot.chain import BotModels, build_bot


def usage(inp: int, out: int) -> dict[str, int]:
    return {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}


def triage_reply(_: list[BaseMessage]) -> AIMessage:
    return tool_reply("Triage", {"category": "comparison", "complexity": "complex", "language": "en"},
                      model_name="gpt-6-luna", usage=usage(240, 30))


def answer_reply(_: list[BaseMessage]) -> AIMessage:
    return tool_reply(
        "QAAnswer",
        {
            "answer": "Use a thread pool for blocking I/O and asyncio for many concurrent sockets.",
            "key_points": ["asyncio needs non-blocking libraries", "threads suit legacy blocking clients"],
            "confidence": 0.82,
            "caveats": [],
            "follow_up_questions": ["How do I run blocking calls inside asyncio?"],
        },
        model_name="gpt-6.2-sol",
        usage=usage(410, 160),
    )


if __name__ == "__main__":
    models = BotModels(
        triage=[ScriptedChatModel(responder=triage_reply)],
        fast=[ScriptedChatModel()],
        # Primary balanced model is down; the fallback answers.
        strong=[FailingChatModel(), ScriptedChatModel(responder=answer_reply)],
    )
    tracker = CostTracker()
    result = build_bot(models).invoke(
        {"question": "Should I use threads or asyncio for an I/O-heavy Python service?"},
        {"callbacks": [TraceTreeHandler(), tracker], "tags": ["demo"]},
    )
    print(result.model_dump_json(indent=2))
    print(f"cost: ${tracker.total_usd:.6f} across {len(tracker.calls)} priced call(s)")
