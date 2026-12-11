# syntax=docker/dockerfile:1
# The agent API image (Section 8.6). Two stages: build a virtualenv, then copy only that.

FROM python:3.13-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m venv /opt/venv && /opt/venv/bin/pip install ".[rag,serve]"

FROM python:3.13-slim
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 AGENT_DOCS_DIR=/app/data
RUN useradd --create-home --uid 10001 app
COPY --from=build /opt/venv /opt/venv
COPY --chown=app examples/data /app/data
WORKDIR /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s CMD \
    python -c "import os, urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz', timeout=2)"
# One worker per container: scale with instances, so per-process state (rate limits, cache,
# breakers) stays easy to reason about. The proxy headers are trusted because only the
# platform's load balancer can reach the container.
CMD ["sh", "-c", "exec uvicorn agent_api.app:create_app --factory --host 0.0.0.0 --port \"$PORT\" \
--workers \"${WEB_CONCURRENCY:-1}\" --proxy-headers --forwarded-allow-ips '*' --timeout-graceful-shutdown 25"]
