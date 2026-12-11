"""FastAPI integration (Section 8.6). Run with: uvicorn agent_api.app:create_app --factory

No `from __future__ import annotations` here: FastAPI resolves Depends() in annotations, and the
dependencies below are closures that a string annotation could not find.
"""

import asyncio
import json
import logging
import math
import time
from collections.abc import AsyncIterable, AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from agent_api.graph import Components, build_graph
from agent_api.security import Authenticator, TokenBucket, request_id
from agent_api.service import AgentService, ChatRequest, ChatResponse, ServiceError, Turn
from agent_api.settings import ApiSettings
from agent_api.wiring import checkpointer, default_components

log = logging.getLogger("agent_api")


def create_app(settings: ApiSettings | None = None, components: Components | None = None) -> FastAPI:
    settings = settings or ApiSettings()
    auth = Authenticator(settings.api_keys)
    limiter = TokenBucket(rate=settings.rate_per_minute / 60, capacity=settings.burst)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with checkpointer(settings) as saver:
            parts = components or default_components(settings)
            graph = build_graph(
                parts, checkpointer=saver, model_call_limit=settings.model_call_limit,
                window_tokens=settings.context_window_tokens, reserve_output=settings.reserve_output_tokens,
                namespace=lambda tenant: f"{tenant}|{settings.prompt_version}|{settings.corpus_version}")
            app.state.saver = saver
            app.state.service = AgentService(graph, settings, parts.policy)
            yield

    app = FastAPI(title="Northwind agent API", version="1.0.0", lifespan=lifespan)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["POST"],
                           allow_headers=["Authorization", "Content-Type", "X-Request-ID"])

    @app.middleware("http")
    async def request_ids(request: Request, call_next):  # noqa: ANN001, ANN202
        request.state.request_id = request_id(request.headers.get("x-request-id"))
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        log.info(json.dumps({"event": "http", "request_id": request.state.request_id, "method": request.method,
                             "path": request.url.path, "status": response.status_code,
                             "ms": round((time.perf_counter() - started) * 1000, 1)}))
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        return JSONResponse({"error": {"code": exc.code, "message": exc.message},
                             "request_id": request.state.request_id}, exc.status_code, headers=headers)

    def tenant(authorization: Annotated[str | None, Header()] = None,
               x_api_key: Annotated[str | None, Header()] = None) -> str:
        bearer = authorization[7:] if authorization and authorization[:7].lower() == "bearer " else None
        who = auth.tenant_for(x_api_key or bearer)
        if who is None:
            raise ServiceError(401, "unauthorized", "A valid API key is required.")
        if (wait := limiter.take(who)) > 0:
            raise ServiceError(429, "rate_limited", "Too many requests.", retry_after=math.ceil(wait))
        return who

    def turn(body: ChatRequest, request: Request, who: Annotated[str, Depends(tenant)]) -> Turn:
        return request.app.state.service.prepare(body, who, request.state.request_id)

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(prepared: Annotated[Turn, Depends(turn)], request: Request) -> ChatResponse:
        return await request.app.state.service.chat(prepared)

    @app.post("/v1/chat/stream", response_class=EventSourceResponse)
    async def chat_stream(prepared: Annotated[Turn, Depends(turn)],
                          request: Request) -> AsyncIterable[ServerSentEvent]:
        async for event in request.app.state.service.stream(prepared):
            yield event

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Liveness: the process answers HTTP. Restarting cannot fix a database outage, so no DB here."""
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        """Readiness: dependencies answer. Load balancers stop routing here while this fails."""
        try:
            await asyncio.wait_for(request.app.state.saver.aget_tuple({"configurable": {"thread_id": "readyz"}}), 2)
        except Exception:  # noqa: BLE001 - any failure means "not ready"
            return JSONResponse({"status": "unavailable", "checkpointer": "error"}, 503)
        return JSONResponse({"status": "ready", "checkpointer": "ok"})

    return app
