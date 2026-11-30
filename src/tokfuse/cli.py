"""Command-line interface for tokfuse (`run`, `mcp`, `status`, `reset`)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .http_proxy import (
    EXIT_WALL_TIMEOUT,
    ProxyConfig,
    TokfuseProxyServer,
    TripEvent,
)
from .ledger import (
    BudgetLedger,
    default_ledger_path,
    read_daily_status,
    reset_daily_ledger,
)
from .mcp_proxy import run_mcp_fuse, terminate_process_tree

SUBCOMMANDS = frozenset({"run", "mcp", "status", "reset"})


def _split_command_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        idx = list(argv).index("--")
        return list(argv[:idx]), list(argv[idx + 1 :])
    return list(argv), []


def _build_run_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tokfuse",
        description=(
            "Fail-closed spend pre-reservation proxy and tool-loop circuit breaker "
            "for CLI and MCP AI agents."
        ),
    )
    p.add_argument("--version", action="version", version=f"tokfuse {__version__}")
    p.add_argument("--max-usd", type=float, default=None, help="Hard session spend cap in USD.")
    p.add_argument("--daily-usd", type=float, default=None, help="Hard UTC daily spend cap in USD (SQLite WAL).")
    p.add_argument("--max-loop", type=int, default=3, help="Trip after N identical or ping-pong tool-call turns (default: 3, 0=off).")
    p.add_argument("--max-calls", type=int, default=None, help="Hard cap on total LLM generation requests.")
    p.add_argument("--max-wall-sec", type=float, default=None, help="Wall-clock timeout in seconds (exits 124).")
    p.add_argument("--default-max-tokens", type=int, default=4096, help="Conservative output token cap reserved when a request omits max_tokens (default: 4096).")
    p.add_argument("--price-in", type=float, default=None, help="Override input token price (USD per 1M tokens).")
    p.add_argument("--price-out", type=float, default=None, help="Override output token price (USD per 1M tokens).")
    p.add_argument("--allow-unknown-model", action="store_true", help="Fallback to $5/$20 per 1M instead of failing closed on unknown model names.")
    p.add_argument("--ledger", type=Path, default=None, help="Custom SQLite ledger path for --daily-usd.")
    p.add_argument("--kill-grace-sec", type=float, default=2.0, help="Seconds between SIGTERM and SIGKILL on trip (default: 2.0).")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON receipt to stderr on exit.")
    p.add_argument("--quiet", "-q", action="store_true", help="Suppress stderr receipt on clean exit.")
    p.add_argument("cmd", nargs="*", help="Command to execute after `--`.")
    return p


def _build_mcp_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tokfuse mcp",
        description="Wrap a stdio MCP server with a `tools/call` loop fuse and orphan process reaper.",
    )
    p.add_argument("--max-calls", type=int, default=100, help="Maximum `tools/call` invocations per session (default: 100, 0=unlimited).")
    p.add_argument("--max-repeat", type=int, default=3, help="Trip on N identical or ping-pong `tools/call` requests (default: 3).")
    p.add_argument("--max-wall-sec", type=float, default=None, help="Optional session wall-clock limit in seconds.")
    p.add_argument("--hard-kill", action="store_true", help="Terminate the MCP server immediately on first trip instead of returning an isError tool result.")
    p.add_argument("--quiet", "-q", action="store_true", help="Suppress trip diagnostics on stderr.")
    p.add_argument("cmd", nargs="*", help="MCP server command and arguments after `--`.")
    return p


def _build_status_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tokfuse status", description="Show today's UTC daily spend ledger.")
    p.add_argument("--ledger", type=Path, default=None, help="Custom SQLite ledger path.")
    p.add_argument("--json", action="store_true", help="Output JSON.")
    return p


def _build_reset_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tokfuse reset", description="Reset local SQLite daily spend ledger.")
    p.add_argument("--ledger", type=Path, default=None, help="Custom SQLite ledger path.")
    p.add_argument("--all", action="store_true", help="Delete all historical daily rows, not only today.")
    return p


def _cmd_run(argv: Sequence[str]) -> int:
    head, tail = _split_command_argv(argv)
    parser = _build_run_parser()
    ns = parser.parse_args(head)
    command = tail or list(ns.cmd)
    if not command:
        parser.print_usage(sys.stderr)
        sys.stderr.write("tokfuse: error: missing command to execute (example: tokfuse --max-usd 1.00 -- python agent.py)\n")
        return 2

    if ns.max_usd is not None and ns.max_usd < 0:
        sys.stderr.write("tokfuse: error: --max-usd must be >= 0\n")
        return 2
    if ns.daily_usd is not None and ns.daily_usd < 0:
        sys.stderr.write("tokfuse: error: --daily-usd must be >= 0\n")
        return 2

    openai_upstream = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    anthropic_upstream = os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"

    ledger_path = ns.ledger or (default_ledger_path() if ns.daily_usd is not None else None)
    ledger = BudgetLedger(
        max_usd=ns.max_usd,
        daily_usd=ns.daily_usd,
        ledger_path=ledger_path,
    )

    proc_ref: list[subprocess.Popen[bytes]] = []
    trip_signal = threading.Event()

    def handle_trip(event: TripEvent) -> None:
        trip_signal.set()
        # Terminate child process group slightly asynchronously so the 429 response flushes cleanly.
        def _reap() -> None:
            time.sleep(0.05)
            if proc_ref:
                terminate_process_tree(proc_ref[0], grace_sec=ns.kill_grace_sec)

        threading.Thread(target=_reap, daemon=True).start()

    cfg = ProxyConfig(
        ledger=ledger,
        openai_upstream=openai_upstream,
        anthropic_upstream=anthropic_upstream,
        max_loop=max(0, ns.max_loop),
        max_calls=ns.max_calls if (ns.max_calls is not None and ns.max_calls > 0) else None,
        default_max_tokens=ns.default_max_tokens,
        price_in_per_1m=ns.price_in,
        price_out_per_1m=ns.price_out,
        allow_unknown_model=ns.allow_unknown_model,
        on_trip=handle_trip,
    )

    proxy = TokfuseProxyServer(cfg)
    proxy.start()

    child_env = os.environ.copy()
    child_env["OPENAI_BASE_URL"] = proxy.openai_base_url
    child_env["ANTHROPIC_BASE_URL"] = proxy.anthropic_base_url
    child_env["TOKFUSE_ACTIVE"] = "1"

    timed_out = False
    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            command,
            env=child_env,
            start_new_session=(os.name == "posix"),
        )
        proc_ref.append(proc)
        try:
            proc.wait(timeout=ns.max_wall_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_process_tree(proc, grace_sec=ns.kill_grace_sec)
    except FileNotFoundError:
        proxy.stop()
        sys.stderr.write(f"tokfuse: command not found: {command[0]}\n")
        return 127
    except KeyboardInterrupt:
        if proc_ref:
            terminate_process_tree(proc_ref[0], grace_sec=ns.kill_grace_sec)
        proxy.stop()
        return 130
    finally:
        proxy.stop()

    elapsed = round(time.monotonic() - started, 3)
    snap = ledger.snapshot()
    trip = proxy.trip_event

    if trip is not None:
        exit_code = trip.exit_code
        status_str = "tripped"
        reason = trip.message
    elif timed_out:
        exit_code = EXIT_WALL_TIMEOUT
        status_str = "wall_timeout"
        reason = f"Wall-clock timeout ({ns.max_wall_sec:g}s) exceeded."
    else:
        exit_code = proc_ref[0].returncode if proc_ref and proc_ref[0].returncode is not None else 0
        status_str = "ok"
        reason = None

    if ns.json:
        receipt = {
            "status": status_str,
            "exit_code": exit_code,
            "trip_kind": trip.kind if trip else ("wall_timeout" if timed_out else None),
            "reason": reason,
            "calls": snap.session_calls,
            "input_tokens": snap.session_input_tokens,
            "output_tokens": snap.session_output_tokens,
            "settled_usd": round(snap.session_settled_usd, 6),
            "max_usd": ns.max_usd,
            "daily_settled_usd": round(snap.daily_settled_usd, 6) if ledger_path else None,
            "daily_usd": ns.daily_usd,
            "elapsed_sec": elapsed,
        }
        sys.stderr.write(json.dumps(receipt) + "\n")
    elif status_str != "ok":
        sys.stderr.write(
            f"[tokfuse] TRIPPED ({trip.kind if trip else 'wall_timeout'}) | {reason} | "
            f"settled=${snap.session_settled_usd:.4f} calls={snap.session_calls}\n"
        )
    elif not ns.quiet:
        limit_part = f"/{ns.max_usd:.4f}" if ns.max_usd is not None else ""
        sys.stderr.write(
            f"[tokfuse] ok | calls={snap.session_calls} "
            f"in={snap.session_input_tokens:,} out={snap.session_output_tokens:,} "
            f"settled=${snap.session_settled_usd:.4f}{limit_part} ({elapsed:.2f}s)\n"
        )

    return exit_code


def _cmd_mcp(argv: Sequence[str]) -> int:
    head, tail = _split_command_argv(argv)
    parser = _build_mcp_parser()
    ns = parser.parse_args(head)
    command = tail or list(ns.cmd)
    if not command:
        parser.print_usage(sys.stderr)
        sys.stderr.write("tokfuse mcp: error: missing MCP server command after `--`\n")
        return 2

    max_calls = ns.max_calls if (ns.max_calls is not None and ns.max_calls > 0) else None
    rc, _ = run_mcp_fuse(
        command,
        max_calls=max_calls,
        max_repeat=max(0, ns.max_repeat),
        max_wall_sec=ns.max_wall_sec,
        hard_kill=ns.hard_kill,
        quiet=ns.quiet,
    )
    return rc


def _cmd_status(argv: Sequence[str]) -> int:
    ns = _build_status_parser().parse_args(list(argv))
    path = ns.ledger or default_ledger_path()
    snap = read_daily_status(path)
    if ns.json:
        print(
            json.dumps(
                {
                    "day_utc": snap.day_utc,
                    "ledger_path": str(path),
                    "settled_usd": round(snap.daily_settled_usd, 6),
                    "reserved_usd": round(snap.daily_reserved_usd, 6),
                    "calls": snap.daily_calls,
                    "tripped": snap.daily_tripped,
                }
            )
        )
    else:
        print(
            f"day={snap.day_utc} settled=${snap.daily_settled_usd:.4f} "
            f"reserved=${snap.daily_reserved_usd:.4f} calls={snap.daily_calls} "
            f"tripped={snap.daily_tripped} ({path})"
        )
    return 0


def _cmd_reset(argv: Sequence[str]) -> int:
    ns = _build_reset_parser().parse_args(list(argv))
    path = ns.ledger or default_ledger_path()
    removed = reset_daily_ledger(path, all_days=ns.all)
    scope = "all days" if ns.all else "today (UTC)"
    print(f"[tokfuse] reset {scope}: cleared {removed} row(s) in {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in SUBCOMMANDS:
        sub = args[0]
        rest = args[1:]
        if sub == "run":
            return _cmd_run(rest)
        if sub == "mcp":
            return _cmd_mcp(rest)
        if sub == "status":
            return _cmd_status(rest)
        if sub == "reset":
            return _cmd_reset(rest)
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
