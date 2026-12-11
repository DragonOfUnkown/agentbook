"""Layer rule from Section 1.3: only the model gateway imports provider packages."""

from __future__ import annotations

import ast
from pathlib import Path

PROVIDER_PACKAGES = {"openai", "anthropic", "langchain_openai", "langchain_anthropic"}
GATEWAY = {"agentbook/llm.py"}
SRC = Path(__file__).resolve().parents[1] / "src"


def imported_roots(tree: ast.AST) -> set[str]:
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_only_the_gateway_imports_provider_sdks() -> None:
    offenders = {
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if path.relative_to(SRC).as_posix() not in GATEWAY
        and imported_roots(ast.parse(path.read_text())) & PROVIDER_PACKAGES
    }
    assert offenders == set()
