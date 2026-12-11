# agentbook

Runnable code for *Agentic AI Systems with LangChain & LangGraph: A Production Engineering Textbook*
by [Mehdi Al Housseini](https://www.linkedin.com/in/mahdialhousseini). This is the complete edition:
Chapters 1 to 9 and all four capstones (Smart Q&A Bot, AI Research Assistant, Multi-Agent Research
System and Production-Ready Agent API).

Every numbered listing in the book is typeset from these files, so the code here is exactly what the
book prints. The code targets LangChain 1.5 and LangGraph 1.2; the `v1.0` tag matches the first
edition, and later commits follow new releases of the libraries.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,rag,graph,serve]"
cp .env.example .env          # add OPENAI_API_KEY and/or ANTHROPIC_API_KEY
python scripts/doctor.py      # checks Python, pins, keys and tracing settings
pytest -q                     # 151 tests; none of them leaves the machine
```

The Postgres round trips also run when a database is available:

```bash
AGENTBOOK_POSTGRES_URL=postgresql://user:pass@localhost:5432/agentbook pytest -q
```

## Where each listing lives

| Listing | File |
| --- | --- |
| 1.1–1.3 | `pyproject.toml`, `.env.example`, `scripts/doctor.py` |
| 1.4–1.5 | `examples/ch01_why.py`, `tests/test_architecture.py` |
| 2.1–2.5 | `scripts/legacy_imports.py`, `src/agentbook/config.py`, `llm.py`, `pricing.py`, `examples/ch02_models.py` |
| 2.6–2.9 | `examples/ch02_messages.py`, `examples/ch02_prompts.py`, `src/qa_bot/prompts.py`, `tests/test_prompts.py` |
| 2.10–2.12 | `src/agentbook/testing.py`, `src/agentbook/tracing.py`, `examples/ch02_lcel.py` |
| 2.13–2.16 | `src/agentbook/structured.py`, `src/qa_bot/schemas.py`, `examples/ch02_structured.py`, `tests/test_structured.py` |
| 2.17–2.21 | `src/qa_bot/chain.py`, `src/qa_bot/cli.py`, `tests/test_qa_bot.py`, `tests/test_provider_errors.py`, `examples/ch02_qa_bot_trace.py` |
| 3.1–3.4 | `examples/ch03_patterns.py`, `examples/ch03_parallel.py`, `tests/test_parallel.py`, `examples/ch03_speculative.py` |
| 3.5–3.8 | `src/qa_bot/branching.py`, `tests/test_branching.py`, `src/agentbook/debugging.py`, `examples/ch03_debugging.py` |
| 4.1–4.4 | `src/agentbook/ingest.py`, `examples/ch04_loaders.py`, `src/agentbook/chunking.py`, `examples/ch04_chunking.py` |
| 4.5–4.7 | `src/agentbook/embeddings.py`, `src/agentbook/offline.py`, `examples/ch04_embeddings.py` |
| 4.8–4.10 | `src/agentbook/vectorstore.py`, `examples/ch04_vectorstore.py`, `tests/test_vectorstore.py` |
| 5.1–5.3 | `src/agentbook/rag.py`, `examples/ch05_rag.py`, `tests/test_rag.py` |
| 5.4–5.6 | `src/agentbook/bm25.py`, `src/agentbook/retrieval.py`, `examples/ch05_retrieval.py` |
| 5.7–5.9 | `src/agentbook/memory.py`, `examples/ch05_memory.py`, `tests/test_memory.py` |
| 5.10–5.15 | `src/research_assistant/` (`schemas.py`, `indexing.py`, `graph.py`, `cli.py`), `tests/test_research_assistant.py`, `examples/ch05_assistant_trace.py` |
| 6.1–6.4 | `examples/ch06_pillars.py`, `ch06_reducers.py`, `ch06_workflow.py`, `ch06_routing.py` |
| 6.5–6.7 | `src/agentbook/sandbox.py`, `examples/ch06_code_writer.py`, `examples/ch06_research_loop.py` |
| 6.8–6.10 | `examples/ch06_hitl.py`, `examples/ch06_checkpoints.py`, `tests/test_graphs.py` |
| 7.1–7.2 | `examples/ch07_react.py`, `src/agentbook/tools.py` |
| 7.3–7.7 | `examples/ch07_supervisor.py`, `ch07_handoffs.py`, `ch07_map_reduce.py`, `ch07_blackboard.py`, `ch07_hierarchy.py` |
| 7.8–7.12 | `src/research_team/` (`state.py`, `graph.py`, `cli.py`), `tests/test_agents.py`, `examples/ch07_team_trace.py` |
| 8.1–8.4 | `src/agentbook/telemetry.py`, `examples/ch08_observability.py`, `src/agentbook/guardrails.py`, `examples/ch08_guardrails.py` |
| 8.5–8.7 | `src/agentbook/evaluation.py`, `examples/data/regression.jsonl`, `examples/ch08_evaluation.py` |
| 8.8–8.11 | `src/agentbook/resilience.py`, `examples/ch08_resilience.py`, `src/agentbook/finops.py`, `examples/ch08_finops.py` |
| 8.12–8.21 | `src/agent_api/` (`settings.py`, `security.py`, `graph.py`, `service.py`, `wiring.py`, `app.py`, `migrate.py`, `probe.py`), `tests/test_agent_api.py`, `scripts/serve_offline.py` |
| 8.22–8.24 | `Dockerfile`, `docker-compose.yml`, `render.yaml` |

`tests/test_production.py` covers the Chapter 8 building blocks. Every example in `examples/` runs
offline with scripted models; run them from this directory, for example `python examples/ch07_team_trace.py`.

## Command-line tools

With keys in `.env`:

```bash
qa-bot ask "What is the difference between a process and a thread?"
research index examples/data && research ask "How long are traces kept?" --session demo
research-team "What should a new on-call engineer know about paging and rollbacks?"
```

## The agent API (Chapter 8)

Try every endpoint without provider keys, with scripted models:

```bash
export AGENT_API_KEYS='{"demo": "'$(python -c "from agent_api.security import key_digest as d; print(d('demo-key-123'))")'"}'
python scripts/serve_offline.py
curl -s localhost:8000/v1/chat -H 'Authorization: Bearer demo-key-123' -H 'Content-Type: application/json' \
     -d '{"message": "How long are audit logs kept?", "session_id": "demo-0001"}'
```

With real models and Postgres, locally:

```bash
docker compose up --build      # Postgres, a one-off migration, then the API on :8000
```

On Render, push this directory as a repository with `render.yaml` at its root, create a Blueprint
from it, and fill in the variables marked `sync: false` when prompted. Render creates the database,
runs `python -m agent_api.migrate` before each deploy, and starts the service once `/healthz` answers.

## Errata and questions

Found a mistake in the book or the code, or a listing that broke with a new library release? Open an
issue in this repository and mention the listing number.

## Licence

The code in this repository is released under the MIT licence (see `LICENSE`). The licence covers
the code only: the book's text and figures are not included, and all rights to them are reserved.
