"""Building the real components and the checkpointer from settings (Section 8.6)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from agent_api.graph import Components
from agent_api.settings import ApiSettings
from agentbook.embeddings import build_embeddings
from agentbook.finops import SemanticCache
from agentbook.guardrails import OutputPolicy
from agentbook.llm import Tier, tier_models
from agentbook.resilience import CircuitBreaker
from agentbook.tools import TicketDesk, search_tool, ticket_tool
from research_team.graph import TeamModels, build_team, research_tool


def default_components(settings: ApiSettings) -> Components:
    """Provider models from agentbook.config, the docs index, the semantic cache, one breaker per model."""
    fast, strong = tier_models(Tier.FAST), tier_models(Tier.FRONTIER)
    docs = search_tool([settings.docs_dir])
    team = build_team(TeamModels(planner=strong, worker=fast[0], reviewer=fast, writer=strong), [docs])
    return Components(
        fast=fast, strong=strong, guard=fast,
        tools=[docs, research_tool(team), ticket_tool(TicketDesk())],  # TicketDesk: swap for your tracker
        cache=SemanticCache(build_embeddings(), threshold=settings.cache_threshold, ttl_s=settings.cache_ttl_s),
        policy=OutputPolicy(canary=settings.canary.get_secret_value(),
                            allowed_domains=frozenset(settings.allowed_link_domains)),
        breakers={tier: [CircuitBreaker(f"{tier}-{i}") for i, _ in enumerate(models)]
                  for tier, models in (("fast", fast), ("strong", strong))},
    )


def connection_kwargs() -> dict:
    # What AsyncPostgresSaver requires: autocommit and dict rows. prepare_threshold=0 keeps it
    # working behind PgBouncer-style poolers that cannot hold prepared statements.
    return {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}


@asynccontextmanager
async def checkpointer(settings: ApiSettings) -> AsyncIterator[BaseCheckpointSaver]:
    """Postgres when a database is configured; otherwise memory (one process; lost on restart)."""
    if settings.database_url is None:
        yield InMemorySaver()
        return
    async with AsyncConnectionPool(settings.database_url.get_secret_value(), min_size=1, max_size=10,
                                   kwargs=connection_kwargs(), open=False) as pool:
        yield AsyncPostgresSaver(pool)  # tables come from `python -m agent_api.migrate`, run once per deploy
