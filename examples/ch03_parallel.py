"""Section 3.2: how RunnableParallel and RunnablePassthrough move data and spend time."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from operator import itemgetter
from typing import Any

from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough


def slow(name: str, seconds: float) -> RunnableLambda:
    """A branch that takes `seconds`, with a real async path so `ainvoke` never blocks."""

    def work(x: dict[str, Any]) -> str:
        time.sleep(seconds)
        return f"{name}:{x['q']}"

    async def awork(x: dict[str, Any]) -> str:
        await asyncio.sleep(seconds)
        return f"{name}:{x['q']}"

    return RunnableLambda(work, afunc=awork, name=name)


fan_out = RunnableParallel(a=slow("a", 0.3), b=slow("b", 0.1), c=slow("c", 0.2))

# A dict literal on either side of | is coerced into a RunnableParallel.
coerced = RunnableLambda(lambda q: {"q": q}) | {"echo": itemgetter("q"), "a": slow("a", 0.05)}

# assign() keeps every input key and adds computed ones; pick() narrows the output.
enriched = RunnablePassthrough.assign(length=lambda x: len(x["q"]), upper=lambda x: x["q"].upper())
narrow = enriched.pick(["q", "length"])


def timed(label: str, call: Callable[[], Any]) -> Any:
    start = time.perf_counter()
    result = call()
    print(f"{label:<30}{time.perf_counter() - start:5.2f}s  {result}")
    return result


if __name__ == "__main__":
    q = {"q": "why"}
    timed("threads (default)", lambda: fan_out.invoke(q))
    timed("threads, max_concurrency=1", lambda: fan_out.invoke(q, {"max_concurrency": 1}))
    timed("asyncio", lambda: asyncio.run(fan_out.ainvoke(q)))
    print("coerced:", coerced.invoke("how"))
    print("assign: ", enriched.invoke(q))
    print("pick:   ", narrow.invoke(q))
    print("stream: ", [list(chunk) for chunk in fan_out.stream(q)])
