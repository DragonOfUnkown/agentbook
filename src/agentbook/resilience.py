"""Resilience (Section 8.4): backoff with jitter, a circuit breaker, and breakers inside fallback chains."""

from __future__ import annotations

import functools
import random
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from enum import StrEnum
from typing import Any, ParamSpec, TypeVar

from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from agentbook.llm import TRANSIENT_ERRORS

P = ParamSpec("P")
R = TypeVar("R")


def backoff_delays(*, attempts: int, base: float, cap: float, rng: Callable[[], float] = random.random) -> Iterator[float]:
    """'Full jitter': the n-th wait is uniform in [0, min(cap, base * 2**n)]. Clients that failed
    together do not retry together."""
    for n in range(attempts - 1):
        yield rng() * min(cap, base * 2**n)


def retry(*, attempts: int = 4, base: float = 0.5, cap: float = 8.0,
          retry_on: tuple[type[BaseException], ...] = TRANSIENT_ERRORS,
          sleep: Callable[[float], None] = time.sleep,
          rng: Callable[[], float] = random.random) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry transient failures. A `retry_after` attribute on the error (HTTP Retry-After) wins over
    the computed delay; anything not in `retry_on` propagates at once."""

    def decorate(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            delays = backoff_delays(attempts=attempts, base=base, cap=cap, rng=rng)
            while True:
                try:
                    return fn(*args, **kwargs)
                except retry_on as exc:
                    delay = next(delays, None)
                    if delay is None:
                        raise
                    sleep(min(cap, float(getattr(exc, "retry_after", None) or delay)))

        return wrapper

    return decorate


class CircuitOpenError(ConnectionError):
    """Raised without calling the provider. A ConnectionError, so fallbacks treat it as transient."""


class State(StrEnum):
    CLOSED = "closed"  # calls flow; failures are counted
    OPEN = "open"  # calls fail fast until reset_after has passed
    HALF_OPEN = "half_open"  # one probe call decides between CLOSED and OPEN


class CircuitBreaker:
    def __init__(self, name: str, *, failure_threshold: int = 5, reset_after: float = 30.0,
                 counts_as_failure: tuple[type[BaseException], ...] = TRANSIENT_ERRORS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.name, self.failure_threshold, self.reset_after = name, failure_threshold, reset_after
        self.counts_as_failure, self.clock = counts_as_failure, clock
        self.state, self.failures, self.opened_at = State.CLOSED, 0, 0.0
        self.transitions: list[tuple[State, State]] = []
        self._lock = threading.Lock()
        self._probing = False

    def _move(self, to: State) -> None:
        self.transitions.append((self.state, to))
        self.state = to

    def _admit(self) -> None:
        with self._lock:
            if self.state is State.OPEN and self.clock() - self.opened_at >= self.reset_after:
                self._move(State.HALF_OPEN)
            if self.state is State.OPEN or (self.state is State.HALF_OPEN and self._probing):
                raise CircuitOpenError(f"circuit {self.name!r} is open")
            self._probing = self.state is State.HALF_OPEN

    def _record(self, ok: bool) -> None:
        with self._lock:
            self._probing = False
            if ok:
                self.failures = 0
                if self.state is not State.CLOSED:
                    self._move(State.CLOSED)
                return
            self.failures += 1
            if self.state is State.HALF_OPEN or self.failures >= self.failure_threshold:
                if self.state is not State.OPEN:
                    self._move(State.OPEN)
                self.opened_at = self.clock()

    def call(self, fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
        self._admit()
        try:
            result = fn(*args, **kwargs)
        except self.counts_as_failure:
            self._record(ok=False)
            raise
        except BaseException:
            self._record(ok=True)  # a 400 or a refusal says nothing about the provider's health
            raise
        self._record(ok=True)
        return result

    async def acall(self, fn: Callable[P, Awaitable[R]], *args: P.args, **kwargs: P.kwargs) -> R:
        self._admit()
        try:
            result = await fn(*args, **kwargs)
        except self.counts_as_failure:
            self._record(ok=False)
            raise
        except BaseException:
            self._record(ok=True)
            raise
        self._record(ok=True)
        return result

    def protect(self, runnable: Runnable) -> Runnable:
        """The breaker as a Runnable: use it inside with_fallbacks so an open circuit costs nothing."""
        def run(value: Any, config: RunnableConfig) -> Any:
            return self.call(runnable.invoke, value, config)

        return RunnableLambda(run, name=f"breaker:{self.name}")


def protected_fallbacks(runnables: Sequence[Runnable], breakers: Sequence[CircuitBreaker]) -> Runnable:
    """Each provider behind its own breaker, then the usual transient-only fallback chain."""
    primary, *rest = [b.protect(r) for r, b in zip(runnables, breakers, strict=True)]
    return primary.with_fallbacks(rest, exceptions_to_handle=TRANSIENT_ERRORS) if rest else primary
