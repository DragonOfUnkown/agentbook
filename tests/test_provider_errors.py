"""Failure paths through the real provider classes, against a local HTTP stub (Section 2.2)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_core.exceptions import ModelAPIError, ModelInvalidRequestError, ModelRateLimitError

from agentbook.config import Settings
from agentbook.llm import build_chat_model, with_provider_fallbacks
from agentbook.testing import ScriptedChatModel


class ErrorHandler(BaseHTTPRequestHandler):
    status = 500  # each stub subclasses this with its own status

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("content-length", 0)))
        body = json.dumps({"type": "error", "error": {"type": "stub_error", "message": "stub"}}).encode()
        self.send_response(self.status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:  # keep test output quiet
        pass


@pytest.fixture
def stub_url() -> Iterator[Callable[[int], str]]:
    """Start a local server that answers every POST with the given HTTP status."""
    servers: list[HTTPServer] = []

    def start(status: int) -> str:
        server = HTTPServer(("127.0.0.1", 0), type("Stub", (ErrorHandler,), {"status": status}))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()


def stubbed(spec: str, url: str, settings: Settings):
    base_url = f"{url}/v1" if spec.startswith("openai:") else url
    return build_chat_model(spec, settings=settings, base_url=base_url, max_retries=0)


@pytest.mark.parametrize("spec", ["openai:gpt-6.2-sol", "anthropic:claude-sonnet-5-5"])
@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, ModelRateLimitError), (529, ModelAPIError), (400, ModelInvalidRequestError)],
)
def test_provider_errors_share_one_hierarchy(
    stub_url: Callable[[int], str], settings: Settings, spec: str, status: int, expected: type
) -> None:
    with pytest.raises(expected):
        stubbed(spec, stub_url(status), settings).invoke("hi")


def test_overload_falls_back_but_a_bad_request_does_not(
    stub_url: Callable[[int], str], settings: Settings
) -> None:
    overloaded = stubbed("anthropic:claude-sonnet-5-5", stub_url(529), settings)
    assert with_provider_fallbacks([overloaded, ScriptedChatModel.of("fallback")]).invoke("hi").text == "fallback"

    rejected = stubbed("openai:gpt-6.2-sol", stub_url(400), settings)
    with pytest.raises(ModelInvalidRequestError):
        with_provider_fallbacks([rejected, ScriptedChatModel.of("never used")]).invoke("hi")
