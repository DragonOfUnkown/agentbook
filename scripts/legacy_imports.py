"""Flag pre-1.0 LangChain imports: python scripts/legacy_imports.py src/ [more paths]"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

# Module prefix -> where that code lives in the 1.x line.
MOVED_MODULES = {
    "langchain.chains": "LCEL composition (prompt | model | parser); langchain_classic.chains while migrating",
    "langchain.memory": "messages in graph state plus a checkpointer, or RunnableWithMessageHistory",
    "langchain.retrievers": "langchain_classic.retrievers",
    "langchain.indexes": "langchain_classic.indexes",
    "langchain.llms": "chat models from init_chat_model",
    "langchain.schema": "langchain_core.messages, langchain_core.documents",
    "langchain.prompts": "langchain_core.prompts",
    "langchain.output_parsers": "langchain_core.output_parsers",
    "langchain.callbacks": "langchain_core.callbacks",
    "langchain.text_splitter": "langchain_text_splitters",
    "langchain.document_loaders": "langchain_community.document_loaders or a partner package",
    "langchain.vectorstores": "a partner package such as langchain_chroma",
}
# (module, name) -> replacement, for names that moved while their module stayed.
MOVED_NAMES = {
    ("langchain", "hub"): "langchain_classic.hub",
    ("langchain.agents", "AgentExecutor"): "langchain.agents.create_agent",
    ("langchain.agents", "initialize_agent"): "langchain.agents.create_agent",
    ("langchain.chat_models", "ChatOpenAI"): "init_chat_model('openai:...') or langchain_openai",
    ("langchain.chat_models", "ChatAnthropic"): "init_chat_model('anthropic:...') or langchain_anthropic",
    ("langchain.embeddings", "OpenAIEmbeddings"): "init_embeddings('openai:...') or langchain_openai",
    ("langgraph.prebuilt", "create_react_agent"): "langchain.agents.create_agent",
}


def findings(path: Path) -> Iterator[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            pairs = [(node.module, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            pairs = [(alias.name, "") for alias in node.names]
        else:
            continue
        for module, name in pairs:
            hint = MOVED_NAMES.get((module, name)) or next(
                (fix for old, fix in MOVED_MODULES.items() if module == old or module.startswith(old + ".")),
                None,
            )
            if hint:
                shown = f"{module}.{name}" if name else module
                yield f"{path}:{node.lineno}: {shown} -> {hint}"


def main(paths: list[str]) -> int:
    files = [f for p in map(Path, paths or ["."]) for f in ([p] if p.is_file() else p.rglob("*.py"))]
    report = [line for f in files for line in findings(f)]
    print("\n".join(report) or "no legacy imports found")
    return 1 if report else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
