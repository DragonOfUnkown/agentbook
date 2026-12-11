"""Command-line entry point: qa-bot ask | stream | batch (Section 2.6)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from langchain_core.runnables import RunnableConfig

from agentbook.config import get_settings
from agentbook.llm import Tier, tier_models
from agentbook.pricing import CostTracker
from qa_bot.chain import BotModels, build_bot, build_streaming_answer


def default_models() -> BotModels:
    settings = get_settings()
    return BotModels(
        triage=tier_models(Tier.FAST, settings=settings, effort="low"),
        fast=tier_models(Tier.FAST, settings=settings),
        strong=tier_models(Tier.BALANCED, settings=settings, effort="medium"),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qa-bot", description="Smart Q&A Bot")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask", help="answer one question as JSON").add_argument("question")
    commands.add_parser("stream", help="stream a plain-text answer").add_argument("question")
    batch = commands.add_parser("batch", help="answer one question per line of a file")
    batch.add_argument("path", type=Path)
    batch.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args(argv)

    models = default_models()
    tracker = CostTracker()
    config: RunnableConfig = {"callbacks": [tracker], "tags": ["cli", args.command]}

    if args.command == "stream":
        for chunk in build_streaming_answer(models.fast).stream({"question": args.question}, config):
            print(chunk, end="", flush=True)
        print()
    else:
        bot = build_bot(models, max_input_tokens=get_settings().max_input_tokens)
        if args.command == "ask":
            print(bot.invoke({"question": args.question}, config).model_dump_json(indent=2))
        else:
            questions = [line.strip() for line in args.path.read_text().splitlines() if line.strip()]
            results = bot.batch(
                [{"question": q} for q in questions],
                {**config, "max_concurrency": args.concurrency},
                return_exceptions=True,
            )
            for question, result in zip(questions, results, strict=True):
                row = {"question": question, "error": repr(result)} if isinstance(result, Exception) else result.model_dump()
                print(json.dumps(row, ensure_ascii=False))

    print(f"cost: ${tracker.total_usd:.6f} across {len(tracker.calls)} model call(s)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
