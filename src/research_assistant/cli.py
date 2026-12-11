"""research index PATH... | research ask QUESTION [--session ID] (Section 5.4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from langchain_core.embeddings import Embeddings

from agentbook.embeddings import EmbeddingSettings, build_embeddings, cached
from agentbook.llm import Tier, tier_models
from research_assistant.graph import AssistantModels, ask, build_assistant, checkpointer
from research_assistant.indexing import build_index, open_retriever


def default_embeddings() -> Embeddings:
    settings = EmbeddingSettings()
    return cached(build_embeddings(settings=settings), namespace=settings.embedding_model,
                  cache_dir=settings.embedding_cache_dir)


def default_models() -> AssistantModels:
    return AssistantModels(fast=tier_models(Tier.FAST, effort="low"), strong=tier_models(Tier.BALANCED))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research")
    parser.add_argument("--index", type=Path, default=Path(".index"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index").add_argument("sources", nargs="+")
    ask_cmd = commands.add_parser("ask")
    ask_cmd.add_argument("question")
    ask_cmd.add_argument("--session", default="default")
    args = parser.parse_args(argv)

    embeddings = default_embeddings()
    if args.command == "index":
        print(build_index(args.sources, args.index, embeddings))
        return 0
    assistant = build_assistant(open_retriever(args.index, embeddings), embeddings, default_models(),
                                checkpointer(args.index / "sessions.sqlite"))
    result = ask(assistant, args.question, session=args.session)
    print(result.model_dump_json(indent=2))
    return 0 if result.grounded else 2  # 2: answered, but not from the documents


if __name__ == "__main__":
    sys.exit(main())
