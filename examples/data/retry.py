"""Retry helpers used by Northwind services (sample code for the chunking examples)."""

import random
import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class RetryError(RuntimeError):
    """Raised when every attempt failed."""


def backoff_delays(attempts: int, base: float = 0.5, cap: float = 8.0) -> list[float]:
    """Full-jitter exponential backoff: uniform(0, min(cap, base * 2**n))."""
    return [random.uniform(0, min(cap, base * 2**n)) for n in range(attempts)]


def retry(call: Callable[[], T], *, attempts: int = 3, retry_on: tuple[type[Exception], ...] = (TimeoutError,)) -> T:
    """Call `call` until it succeeds or the attempts run out."""
    last: Exception | None = None
    for delay in [0.0, *backoff_delays(attempts - 1)]:
        time.sleep(delay)
        try:
            return call()
        except retry_on as error:
            last = error
    raise RetryError(f"gave up after {attempts} attempts") from last


class CircuitOpen(RuntimeError):
    """Raised instead of calling a dependency that is known to be failing."""
