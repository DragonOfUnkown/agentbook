"""Run model-written Python and its tests in a child process with time and memory limits (Section 6.5).

This contains honest mistakes: infinite loops, runaway memory, a crash. It is not a security
boundary. Code from a model that can be steered by untrusted input belongs in a container or
microVM with no network, no secrets and a read-only filesystem.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunResult:
    passed: bool
    output: str  # the tail of stdout and stderr, what a reviewer model gets to read
    timed_out: bool = False


def _limits(memory_mb: int, cpu_seconds: int) -> Callable[[], None]:
    def apply() -> None:  # runs in the child, between fork and exec
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))

    return apply


def run_tests(code: str, tests: str, *, timeout_s: float = 20.0, memory_mb: int = 1024,
              max_output: int = 3_000) -> RunResult:
    """Write `solution.py` and `test_solution.py` to a fresh directory and run pytest there."""
    with tempfile.TemporaryDirectory() as workdir:
        Path(workdir, "solution.py").write_text(code)
        Path(workdir, "test_solution.py").write_text(tests)
        command = [sys.executable, "-I", "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider"]
        try:
            proc = subprocess.run(
                command,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={"PATH": os.environ.get("PATH", "")},  # no API keys or tokens reach the child
                preexec_fn=_limits(memory_mb, int(timeout_s) + 1) if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return RunResult(passed=False, output=f"timed out after {timeout_s:.0f}s", timed_out=True)
    return RunResult(passed=proc.returncode == 0, output=(proc.stdout + proc.stderr)[-max_output:])
