"""API-key authentication, per-tenant rate limiting and request IDs (Section 8.6)."""

from __future__ import annotations

import hashlib
import hmac
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping


def key_digest(key: str) -> str:
    """What goes into AGENT_API_KEYS. Keys are random 32-byte tokens, so a fast hash is enough."""
    return hashlib.sha256(key.encode()).hexdigest()


class Authenticator:
    def __init__(self, digests: Mapping[str, str]) -> None:
        self._digests = {tenant: bytes.fromhex(d) for tenant, d in digests.items()}

    def tenant_for(self, presented: str | None) -> str | None:
        """Constant-time comparison against every tenant, so timing reveals neither key nor tenant."""
        if not presented:
            return None
        candidate = hashlib.sha256(presented.encode()).digest()
        match = None
        for tenant, expected in self._digests.items():
            if hmac.compare_digest(candidate, expected):
                match = tenant
        return match


class TokenBucket:
    """`rate` tokens per second refill each key's bucket up to `capacity`. In-process: with several
    instances, each enforces its own share; use Redis or the gateway for a global limit."""

    def __init__(self, *, rate: float, capacity: int, clock: Callable[[], float] = time.monotonic) -> None:
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, last refill)
        self._lock = threading.Lock()

    def take(self, key: str) -> float:
        """0.0 if the request may proceed, else the seconds until it could (for Retry-After)."""
        with self._lock:
            now = self.clock()
            tokens, last = self._buckets.get(key, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1:
                self._buckets[key] = (tokens - 1, now)
                return 0.0
            self._buckets[key] = (tokens, now)
            return (1 - tokens) / self.rate


SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")


def request_id(incoming: str | None) -> str:
    """Keep a well-formed ID from the caller or the gateway; otherwise mint one. Never echo raw input."""
    return incoming if incoming and SAFE_ID.fullmatch(incoming) else uuid.uuid4().hex
