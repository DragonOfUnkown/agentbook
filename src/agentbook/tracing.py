"""A dependency-free run-tree printer for local debugging (Section 2.4, extended in 3.4)."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, TextIO
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


class TraceTreeHandler(BaseCallbackHandler):
    """Prints each run as it starts and ends, indented by its depth in the run tree."""

    def __init__(self, stream: TextIO = sys.stdout) -> None:
        self.stream = stream
        self.lines: list[str] = []
        self._depth: dict[UUID, int] = {}
        self._label: dict[UUID, str] = {}
        self._t0: dict[UUID, float] = {}
        self._lock = threading.Lock()

    def _start(self, kind: str, name: str, run_id: UUID, parent_run_id: UUID | None) -> None:
        with self._lock:
            depth = self._depth.get(parent_run_id, -1) + 1 if parent_run_id else 0
            self._depth[run_id] = depth
            self._label[run_id] = f"{kind}:{name}"
            self._t0[run_id] = time.perf_counter()
            self._emit(f"{'  ' * depth}> {self._label[run_id]}")

    def _end(self, run_id: UUID, suffix: str = "") -> None:
        with self._lock:
            ms = (time.perf_counter() - self._t0.pop(run_id, time.perf_counter())) * 1000
            depth = self._depth.get(run_id, 0)
            self._emit(f"{'  ' * depth}< {self._label.get(run_id, '?')} {ms:.1f} ms{suffix}")

    def _emit(self, line: str) -> None:
        self.lines.append(line)
        print(line, file=self.stream)

    def on_chain_start(self, serialized: dict[str, Any] | None, inputs: Any, *, run_id: UUID,
                       parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name", "chain")
        self._start(kwargs.get("run_type") or "chain", name, run_id, parent_run_id)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, f" ERROR {type(error).__name__}")

    def on_chat_model_start(self, serialized: dict[str, Any] | None, messages: Any, *, run_id: UUID,
                            parent_run_id: UUID | None = None, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name", "chat_model")
        self._start("chat_model", name, run_id, parent_run_id)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        usage = None
        try:
            usage = response.generations[0][0].message.usage_metadata
        except (AttributeError, IndexError):
            pass
        tokens = f" tokens={usage['input_tokens']}/{usage['output_tokens']}" if usage else ""
        self._end(run_id, tokens)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, f" ERROR {type(error).__name__}")
