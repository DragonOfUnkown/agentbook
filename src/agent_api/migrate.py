"""Create or upgrade the checkpoint tables. Runs once per deploy, before any web worker starts
(Render's preDeployCommand; the `migrate` service in docker-compose.yml)."""

from __future__ import annotations

import asyncio
import sys

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import AsyncConnection

from agent_api.settings import ApiSettings
from agent_api.wiring import connection_kwargs


async def migrate(url: str) -> None:
    async with await AsyncConnection.connect(url, **connection_kwargs()) as conn:
        await AsyncPostgresSaver(conn).setup()


def main() -> int:
    settings = ApiSettings()
    if settings.database_url is None:
        print("AGENT_DATABASE_URL (or DATABASE_URL) is not set", file=sys.stderr)
        return 2
    asyncio.run(migrate(settings.database_url.get_secret_value()))
    print("checkpoint tables are up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
