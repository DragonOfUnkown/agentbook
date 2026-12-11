"""Serve the agent API with scripted models, so every endpoint can be tried without provider keys.

    export AGENT_API_KEYS='{"demo": "'$(python -c "from agent_api.security import key_digest as d; print(d('demo-key-123'))")'"}'
    python scripts/serve_offline.py            # memory checkpointer, or set AGENT_DATABASE_URL
    curl -s localhost:8000/v1/chat -H 'Authorization: Bearer demo-key-123' \\
         -H 'Content-Type: application/json' -d '{"message": "How long are audit logs kept?", "session_id": "demo-0001"}'
"""

from __future__ import annotations

import logging
import os
import re

import uvicorn
from langchain_core.messages import AIMessage, BaseMessage

from agent_api.app import create_app
from agent_api.graph import Components
from agent_api.settings import ApiSettings
from agentbook.finops import SemanticCache
from agentbook.guardrails import OutputPolicy
from agentbook.offline import HashEmbeddings
from agentbook.testing import ScriptedChatModel, tool_reply
from agentbook.tools import TicketDesk, search_tool, ticket_tool

USAGE = {"input_tokens": 400, "output_tokens": 60, "total_tokens": 460}


def agent_reply(messages: list[BaseMessage]) -> AIMessage:
    """Search first; then answer with the first sentence of the top excerpt, cited by its label."""
    last = messages[-1]
    if last.type == "human":
        return tool_reply("search_docs", {"query": last.text}, model_name="gpt-6-luna", usage=USAGE)
    label, _, body = last.text.partition("\n")
    prose = " ".join(line for line in body.splitlines() if not line.lstrip().startswith("#"))
    sentence = re.split(r"(?<=\.)\s", " ".join(prose.split()), maxsplit=1)[0]
    return AIMessage(f"{sentence} {label}", usage_metadata=USAGE, response_metadata={"model_name": "gpt-6-luna"})


def guard_reply(messages: list[BaseMessage]) -> AIMessage:
    return tool_reply("GuardVerdict", {"allow": True, "category": "ok", "reason": "offline demo"})


def offline_components(settings: ApiSettings) -> Components:
    model = ScriptedChatModel(responder=agent_reply)
    return Components(
        fast=[model], strong=[model], guard=[ScriptedChatModel(responder=guard_reply)],
        tools=[search_tool([settings.docs_dir]), ticket_tool(TicketDesk())],
        cache=SemanticCache(HashEmbeddings(), threshold=0.95, ttl_s=settings.cache_ttl_s),
        policy=OutputPolicy(canary=settings.canary.get_secret_value(),
                            allowed_domains=frozenset(settings.allowed_link_domains)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = ApiSettings()
    uvicorn.run(create_app(settings, offline_components(settings)), host="127.0.0.1",
                port=int(os.environ.get("PORT", "8000")), log_level="warning")
