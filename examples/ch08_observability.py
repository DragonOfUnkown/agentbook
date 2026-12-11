"""Section 8.1: latency, errors and cost per step for 40 requests to the Smart Q&A Bot, offline."""

from __future__ import annotations

import random
import time

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langsmith import traceable, tracing_context

from agentbook.telemetry import cost_by_model, mask, recorder_and_costs, request_metadata, step_stats
from agentbook.testing import FailingChatModel, ScriptedChatModel, tool_reply
from qa_bot.chain import BotModels, build_bot
from qa_bot.prompts import ANSWER_VERSION, TRIAGE_VERSION

rng = random.Random(7)


def usage(i: int, o: int) -> UsageMetadata:
    return {"input_tokens": i, "output_tokens": o, "total_tokens": i + o}


def triage(messages: list[BaseMessage]) -> AIMessage:
    time.sleep(rng.uniform(0.005, 0.02))
    complex_ = "design" in messages[-1].text.lower()
    return tool_reply("Triage", {"category": "how_to" if complex_ else "factual",
                                 "complexity": "complex" if complex_ else "simple", "language": "en"},
                      model_name="gpt-6-luna", usage=usage(240, 30))


def answer(model_name: str, delay: tuple[float, float]):
    def reply(messages: list[BaseMessage]) -> AIMessage:
        time.sleep(rng.uniform(*delay))
        return tool_reply("QAAnswer", {"answer": "...", "key_points": [], "confidence": 0.8, "caveats": [],
                                       "follow_up_questions": []}, model_name=model_name, usage=usage(600, 220))
    return reply


bot = build_bot(BotModels(
    triage=[ScriptedChatModel(responder=triage)],
    fast=[ScriptedChatModel(responder=answer("gpt-6-luna", (0.01, 0.03)))],
    strong=[FailingChatModel(), ScriptedChatModel(responder=answer("gpt-6.2-sol", (0.04, 0.12)))],
))


@traceable(run_type="tool", name="lookup_account")  # plain Python appears in the same trace
def lookup_account(user_id: str) -> dict[str, str]:
    return {"user": user_id, "plan": "enterprise"}


if __name__ == "__main__":
    recorder, costs = recorder_and_costs()
    questions = [("Design a retry policy for payments" if n % 4 == 0 else f"What is a SEV{n % 3 + 1}?")
                 for n in range(40)]
    with tracing_context(enabled=False):  # set LANGSMITH_TRACING=true to send these runs to LangSmith
        for n, question in enumerate(questions):
            meta = request_metadata(request_id=f"req-{n}", user_id="ada@example.com",
                                    prompt_versions={"triage": TRIAGE_VERSION, "answer": ANSWER_VERSION})
            bot.invoke({"question": question}, {"callbacks": [recorder, costs], "metadata": meta})
        lookup_account("ada@example.com")

    print(f"{'step':<26}{'type':<7}{'calls':>6}{'errors':>7}{'p50 ms':>8}{'p95 ms':>8}")
    for s in step_stats(recorder.steps(), run_types=("llm",)) + step_stats(
            s for s in recorder.steps() if s.name in ("triage", "answer_fast", "answer_strong")):
        print(f"{s.name:<26}{s.run_type:<7}{s.calls:>6}{s.errors:>7}{s.p50_ms:>8.1f}{s.p95_ms:>8.1f}")
    for model, (tokens_in, tokens_out, usd) in cost_by_model(costs).items():
        print(f"{model:<14} in={tokens_in:>6} out={tokens_out:>6} ${usd:.4f}")
    print("total: $%.4f for %d requests" % (costs.total_usd, len(questions)))
    print(mask({"question": "Reset MFA for ada@example.com", "meta": {"cc": ["bob@example.org"]}}))
