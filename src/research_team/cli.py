"""research-team QUESTION [--docs PATH ...]: the multi-agent report on the command line (Section 7.6)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agentbook.llm import Tier, tier_models
from agentbook.tools import search_tool
from research_team.graph import TeamModels, build_team, new_request


def default_models() -> TeamModels:
    fast, balanced = tier_models(Tier.FAST, effort="low"), tier_models(Tier.BALANCED)
    return TeamModels(planner=fast, worker=balanced[0], reviewer=fast, writer=balanced)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research-team")
    parser.add_argument("question")
    parser.add_argument("--docs", nargs="+", type=Path, default=[Path("examples/data")])
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args(argv)
    team = build_team(default_models(), [search_tool(args.docs)], max_rounds=args.rounds)
    final = team.invoke(new_request(args.question), {"recursion_limit": 40, "run_name": "research_team"})
    print(final["report"].model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
