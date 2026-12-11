"""Check that this machine can run the book's code: python scripts/doctor.py"""

from __future__ import annotations

import os
import sys
from importlib.metadata import PackageNotFoundError, version

PINS = {
    "langchain": "1.5.2",
    "langchain-core": "1.9.2",
    "langchain-openai": "1.8.8",
    "langchain-anthropic": "1.9.0",
    "langgraph": "1.2.25",
    "langsmith": "0.16.10",
}
PROVIDER_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")


def find_problems() -> list[str]:
    problems: list[str] = []
    if sys.version_info < (3, 11):
        problems.append(f"Python {sys.version.split()[0]} found; 3.11+ is required")
    for package, pinned in PINS.items():
        try:
            installed = version(package)
        except PackageNotFoundError:
            problems.append(f"{package} is not installed (pin: {pinned})")
            continue
        if installed != pinned:
            problems.append(f"{package} {installed} differs from the pinned {pinned}")
    missing = [key for key in PROVIDER_KEYS if not os.getenv(key)]
    if len(missing) == len(PROVIDER_KEYS):
        problems.append("no provider key set; live examples need at least one")
    elif missing:
        problems.append(f"{', '.join(missing)} unset; cross-provider fallbacks will fail")
    if os.getenv("LANGSMITH_TRACING", "").lower() == "true" and not os.getenv("LANGSMITH_API_KEY"):
        problems.append("LANGSMITH_TRACING=true but LANGSMITH_API_KEY is unset")
    return problems


def main() -> int:
    problems = find_problems()
    for problem in problems:
        print(f"[!] {problem}")
    if not problems:
        print("[ok] environment matches the book's baseline")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
