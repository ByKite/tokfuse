"""MCP stdio JSON-RPC 2.0 circuit breaker and orphan process-group reaper."""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import IO, Any

from .http_proxy import EXIT_LOOP_TRIPPED, EXIT_WALL_TIMEOUT
from .loop_detector import LoopDetector


@dataclass(slots=True)
class MCPStats:
    total_tool_calls: int = 0
    blocked_calls: int = 0
    tripped_reason: str | None = None


def terminate_process_tree(proc: subprocess.Popen[bytes], *, grace_sec: float = 2.0) -> None:
    """Terminate a child process and its entire POSIX session/process group cleanly."""
    if proc.poll() is not None:
        return

    pgid: int | None = None
    if os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            return

    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return

    deadline = time.monotonic() + max(0.05, grace_sec)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)

    try:
        if pgid is not None:
            os.killpg(pgid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=1.0)


def _make_blocked_tool_result(req_id: Any, message: str) -> bytes:
    envelope = {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "isError": True,
            "content": [{"type": "text", "text": message}],
        },
    }
    return (json.dumps(envelope, separators=(",", ":")) + "\n").encode("utf-8")


def run_mcp_fuse(
    command: list[str],
    *,
    max_calls: int | None = 100,
    max_repeat: int = 3,
    max_wall_sec: float | None = None,
    hard_kill: bool = False,
    quiet: bool = False,
    client_in: IO[bytes] | None = None,
    client_out: IO[bytes] | None = None,
    err_out: IO[str] | None = None,
) -> tuple[int, MCPStats]:
    """Run an MCP server over stdio, intercepting runaway `tools/call` loops."""
    in_stream = client_in if client_in is not None else sys.stdin.buffer
    out_stream = client_out if client_out is not None else sys.stdout.buffer
    err_stream = err_out if err_out is not None else sys.stderr

    stats = MCPStats()
    detector = LoopDetector(max_repeat=max_repeat)
    out_lock = threading.Lock()
    stop_event = threading.Event()
    exit_override: list[int] = []

    try:
        child_stderr: Any = err_stream if err_stream.fileno() >= 0 else None
    except (AttributeError, io.UnsupportedOperation, OSError):
        child_stderr = None

    proc = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=child_stderr,
        start_new_session=(os.name == "posix"),
    )

    assert proc.stdin is not None
    assert proc.stdout is not None

    def write_client(data: bytes) -> None:
        with out_lock:
            out_stream.write(data)
            out_stream.flush()

    def forward_server_stdout() -> None:
        assert proc.stdout is not None
        try:
            while not stop_event.is_set():
                line = proc.stdout.readline()
                if not line:
                    break
                write_client(line)
        except OSError:
            pass
        finally:
            stop_event.set()

    def watch_wall_clock() -> None:
        if max_wall_sec is None:
            return
        if not stop_event.wait(timeout=max_wall_sec):
            stats.tripped_reason = f"Wall-clock timeout ({max_wall_sec:g}s) exceeded."
            if not quiet:
                err_stream.write(f"[tokfuse] MCP TRIPPED: {stats.tripped_reason}\n")
                err_stream.flush()
            exit_override.append(EXIT_WALL_TIMEOUT)
            stop_event.set()
            terminate_process_tree(proc)

    stdout_thread = threading.Thread(target=forward_server_stdout, name="tokfuse-mcp-out", daemon=True)
    stdout_thread.start()

    if max_wall_sec is not None:
        timer_thread = threading.Thread(target=watch_wall_clock, name="tokfuse-mcp-wall", daemon=True)
        timer_thread.start()

    try:
        while not stop_event.is_set():
            raw_line = in_stream.readline()
            if not raw_line:
                # Host client closed stdin -> reap MCP child immediately so no orphan lingers.
                break

            stripped = raw_line.strip()
            if stripped.startswith(b"{"):
                try:
                    msg = json.loads(stripped.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    msg = None

                if isinstance(msg, dict) and msg.get("method") == "tools/call" and "id" in msg:
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    tool_name = str(params.get("name") or "")
                    tool_args = params.get("arguments", {})
                    stats.total_tool_calls += 1

                    block_reason: str | None = None
                    if max_calls is not None and stats.total_tool_calls > max_calls:
                        block_reason = (
                            f"[tokfuse] CIRCUIT BREAKER TRIPPED: MCP tools/call #{stats.total_tool_calls} "
                            f"exceeded --max-calls {max_calls}. Stop calling tools and report current state."
                        )
                    else:
                        trip = detector.record(tool_name, tool_args)
                        if trip is not None:
                            block_reason = (
                                f"[tokfuse] CIRCUIT BREAKER TRIPPED ({trip.pattern}, {trip.repeats}x): "
                                f"{trip.tool_summary}. Identical or oscillating tool calls were blocked; "
                                "change your approach or stop and report the blocker."
                            )

                    if block_reason is not None:
                        stats.blocked_calls += 1
                        stats.tripped_reason = block_reason
                        if not quiet:
                            err_stream.write(f"{block_reason}\n")
                            err_stream.flush()

                        if hard_kill or stats.blocked_calls >= 3:
                            exit_override.append(EXIT_LOOP_TRIPPED)
                            stop_event.set()
                            terminate_process_tree(proc)
                            break

                        write_client(_make_blocked_tool_result(msg["id"], block_reason))
                        continue

            try:
                proc.stdin.write(raw_line)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                break
    finally:
        with contextlib.suppress(OSError):
            proc.stdin.close()
        if not exit_override:
            stdout_thread.join(timeout=1.5)
        stop_event.set()
        terminate_process_tree(proc, grace_sec=1.0)
        stdout_thread.join(timeout=1.0)

    if exit_override:
        return exit_override[0], stats
    rc = proc.poll()
    return (rc if rc is not None else 0), stats
