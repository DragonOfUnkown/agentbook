"""Probe every configured model route with a tiny request; exit 1 if any fails (Section 8.4).

A fallback that is never exercised fails exactly when it is needed: an expired key or a retired
model ID surfaces during the primary's outage. Run this on a schedule (render.yaml's cron job).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from agentbook.config import Settings, get_settings
from agentbook.llm import build_chat_model


@dataclass(frozen=True)
class ProbeResult:
    route: str
    ok: bool
    ms: float
    detail: str


def configured_routes(settings: Settings) -> list[str]:
    specs = [settings.fast_model, settings.fast_fallback, settings.balanced_model, settings.balanced_fallback,
             settings.frontier_model, settings.frontier_fallback]
    return list(dict.fromkeys(s for s in specs if s))  # each route once, in tier order


def probe(models: Mapping[str, BaseChatModel], *, prompt: str = "Reply with the single word OK.") -> list[ProbeResult]:
    results = []
    for route, model in models.items():
        start = time.perf_counter()
        try:
            reply = model.invoke(prompt)
            ok, detail = bool(reply.text.strip()), reply.text.strip()[:20]
        except Exception as exc:  # noqa: BLE001 - every failure is a finding
            ok, detail = False, f"{type(exc).__name__}: {str(exc)[:80]}"
        results.append(ProbeResult(route, ok, round((time.perf_counter() - start) * 1000, 1), detail))
    return results


def main() -> int:
    settings = get_settings()
    models = {spec: build_chat_model(spec, settings=settings, max_tokens=16) for spec in configured_routes(settings)}
    results = probe(models)
    for r in results:
        print(f"{'ok  ' if r.ok else 'FAIL'} {r.route:<36} {r.ms:>8.1f} ms  {r.detail}")
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
