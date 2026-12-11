"""Section 3.2: speculative execution. Start the cheap answer while triage runs; keep it if triage agrees."""

from __future__ import annotations

import time
from operator import itemgetter
from typing import Any

from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnableParallel, RunnablePassthrough

calls: list[str] = []


def step(name: str, seconds: float, result: Any) -> RunnableLambda:
    def run(x: dict[str, Any]) -> Any:
        calls.append(name)
        time.sleep(seconds)
        return result(x) if callable(result) else result

    return RunnableLambda(run, name=name)


triage = step("triage", 0.30, lambda x: "complex" if "design" in x["q"] else "simple")
fast = step("fast", 0.20, lambda x: f"fast answer to {x['q']!r}")
strong = step("strong", 0.60, lambda x: f"strong answer to {x['q']!r}")

sequential = RunnablePassthrough.assign(route=triage) | RunnableBranch(
    (lambda s: s["route"] == "simple", fast), strong)

speculative = RunnableParallel(route=triage, draft=fast, q=itemgetter("q")) | RunnableBranch(
    (lambda s: s["route"] == "simple", itemgetter("draft")),  # the draft is already done
    strong)  # the draft is discarded: its tokens were spent for nothing

if __name__ == "__main__":
    for question in ["what is a SEV2?", "design a rollback plan"]:
        for name, chain in [("sequential", sequential), ("speculative", speculative)]:
            calls.clear()
            start = time.perf_counter()
            chain.invoke({"q": question})
            print(f"{question!r:<26} {name:<11} {time.perf_counter() - start:.2f} s  calls={sorted(calls)}")
