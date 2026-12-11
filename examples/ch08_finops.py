"""Section 8.5: complexity routing in an agent, a calibrated semantic cache, budgets and windows."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from agentbook.finops import (BudgetExceeded, ComplexityRouter, ContextOverflow, SemanticCache, TokenBudget,
                              calibrate, complexity, enforce_window)
from agentbook.offline import HashEmbeddings
from agentbook.testing import ScriptedChatModel

QUESTIONS = [
    "How long are audit logs kept?",
    "Compare blue-green and canary releases for payments-api and design a rollback plan. Why?",
    "Why did checkout fail?\n```\nTraceback (most recent call last):\n  File \"pool.py\"\n```",
]
PAIRS = [  # (a, b, same answer?) labelled by a person, including hard negatives
    ("How long are audit logs kept?", "How long do we keep the audit logs?", True),
    ("How long are audit logs kept?", "audit logs retention period", True),
    ("Who is paged for SEV2 alerts?", "Which engineer gets paged for a SEV2?", True),
    ("How long are audit logs kept?", "How long are application logs kept?", False),
    ("Who is paged for SEV2 alerts?", "Who is paged for SEV3 alerts?", False),
    ("Can we deploy on Friday?", "Can we deploy on Thursday?", False),
]


def tier_model(name: str) -> ScriptedChatModel:
    return ScriptedChatModel(responder=lambda msgs: AIMessage(f"[{name}] answer", response_metadata={"model_name": name}))


if __name__ == "__main__":
    for q in QUESTIONS:
        c = complexity(q)
        print(f"{c.score:.1f} {'strong' if c.score >= 0.5 else 'fast':<6} {q.splitlines()[0][:52]:<54} {c.reasons}")

    fast, strong = tier_model("luna"), tier_model("sol")
    agent = create_agent(fast, tools=[], middleware=[ComplexityRouter({"fast": [fast], "strong": [strong]})])
    print([agent.invoke({"messages": [HumanMessage(q)]})["messages"][-1].text for q in QUESTIONS])

    embeddings = HashEmbeddings()
    scored = calibrate(embeddings, PAIRS)
    for sim, a, b, same in scored:
        print(f"  {sim:.2f} {'same' if same else 'DIFF':<4} {a!r} ~ {b!r}")
    threshold = round(max(sim for sim, *_, same in scored if not same) + 0.01, 2)
    recall = sum(sim >= threshold for sim, *_, same in scored if same)
    print(f"  threshold {threshold}: {recall} of {sum(s for *_, s in scored)} paraphrases would hit")
    cache = SemanticCache(embeddings, threshold=threshold, ttl_s=3600)
    ns = "tenant=northwind|prompt=rag-v1|corpus=2026-12-01"
    cache.store("How long are audit logs kept?", "400 days [1]", namespace=ns)
    for q in ["how long are AUDIT logs kept", "How long do we keep the audit logs?",
              "How long are application logs kept?"]:
        hit = cache.lookup(q, namespace=ns)
        print(f"  {q!r} -> " + (f"hit {hit[0]!r} (similarity {hit[1]:.2f})" if hit else "miss"))
    other = cache.lookup("How long are audit logs kept?", namespace="tenant=acme|prompt=rag-v1|corpus=2026-12-01")
    print("  same question, other tenant ->", "hit" if other else "miss")

    budget = TokenBudget(max_tokens=400)
    looping = ScriptedChatModel(responder=lambda msgs: AIMessage("more", usage_metadata={
        "input_tokens": 120, "output_tokens": 30, "total_tokens": 150}))
    try:
        for turn in range(10):
            looping.invoke([HumanMessage("keep going " * 20)], {"callbacks": [budget]})
    except BudgetExceeded as exc:
        print(f"stopped at call {turn + 1}: {exc}")

    history: list[BaseMessage] = [SystemMessage("You are concise.")]
    for n in range(30):
        history += [HumanMessage(f"question {n} " + "detail " * 30), AIMessage(f"answer {n} " + "words " * 40)]
    history.append(HumanMessage("And the latest question?"))
    kept = enforce_window(history, context_window=1_000, reserve_output=300)
    print(f"window: kept {len(kept)} of {len(history)} messages; first kept: {kept[1].text[:12]!r}")
    try:
        enforce_window([*history, HumanMessage("x " * 5_000)], context_window=1_000, reserve_output=300)
    except ContextOverflow as exc:
        print("overflow:", exc)
