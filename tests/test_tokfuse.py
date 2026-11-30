"""End-to-end unit and integration tests for tokfuse."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from tokfuse.cli import main as cli_main
from tokfuse.http_proxy import (
    EXIT_BUDGET_TRIPPED,
    EXIT_LOOP_TRIPPED,
    EXIT_WALL_TIMEOUT,
    ProxyConfig,
    TokfuseProxyServer,
    build_upstream_url,
)
from tokfuse.ledger import (
    BudgetExceededError,
    BudgetLedger,
    read_daily_status,
    reset_daily_ledger,
)
from tokfuse.loop_detector import (
    LoopDetector,
    canonicalize_args,
    detect_loop_in_sequence,
    extract_request_tool_turns,
)
from tokfuse.mcp_proxy import run_mcp_fuse
from tokfuse.pricing import UnknownModelError, resolve_rate

# ---------------------------------------------------------------------------
# 1. Pricing & Route Resolution
# ---------------------------------------------------------------------------


def test_pricing_resolution_and_fail_closed() -> None:
    rate = resolve_rate("anthropic/claude-sonnet-4-20250514")
    assert rate.input_per_1m == pytest.approx(3.0)
    assert rate.output_per_1m == pytest.approx(15.0)
    # 1,000 uncached input ($0.003) + 1,000 cached ($0.0003) + 500 output ($0.0075)
    assert rate.cost_usd(2000, 500, cached_input_tokens=1000) == pytest.approx(0.0108)

    with pytest.raises(UnknownModelError):
        resolve_rate("mystery-unpriced-llm-v9")

    fallback = resolve_rate("mystery-unpriced-llm-v9", allow_unknown=True)
    assert fallback.output_per_1m == pytest.approx(20.0)

    custom = resolve_rate("anything", override_in_per_1m=1.0, override_out_per_1m=2.0)
    assert custom.cost_usd(1_000_000, 500_000) == pytest.approx(2.0)


def test_build_upstream_url_deduplicates_v1() -> None:
    prov, url = build_upstream_url(
        "/openai/v1/chat/completions",
        openai_upstream="https://api.openai.com/v1",
        anthropic_upstream="https://api.anthropic.com",
    )
    assert prov == "openai"
    assert url == "https://api.openai.com/v1/chat/completions"

    prov2, url2 = build_upstream_url(
        "/anthropic/v1/messages?beta=true",
        openai_upstream="https://api.openai.com/v1",
        anthropic_upstream="https://api.anthropic.com",
    )
    assert prov2 == "anthropic"
    assert url2 == "https://api.anthropic.com/v1/messages?beta=true"


# ---------------------------------------------------------------------------
# 2. Atomic Pre-Reservation Ledger (Concurrency & Daily SQLite WAL)
# ---------------------------------------------------------------------------


def test_concurrent_reservations_never_overshoot() -> None:
    ledger = BudgetLedger(max_usd=0.50)
    barrier = threading.Barrier(8)
    successes: list[str] = []
    rejections: list[BudgetExceededError] = []
    mu = threading.Lock()

    def worker() -> None:
        barrier.wait()
        try:
            res = ledger.reserve(
                model="gpt-4o",
                worst_case_usd=0.20,
                est_input_tokens=100,
                max_output_tokens=1000,
            )
            with mu:
                successes.append(res.reservation_id)
        except BudgetExceededError as exc:
            with mu:
                rejections.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # At $0.20 worst-case each against $0.50 cap, strictly 2 succeed ($0.40) and 6 fail-closed!
    assert len(successes) == 2
    assert len(rejections) == 6

    # Settling the first reservation at $0.02 actual refunds $0.18 -> $0.28 remaining, allowing 1 more!
    ledger.settle(successes[0], actual_usd=0.02, input_tokens=100, output_tokens=20)
    extra = ledger.reserve(
        model="gpt-4o",
        worst_case_usd=0.20,
        est_input_tokens=100,
        max_output_tokens=1000,
    )
    assert extra.reservation_id


def test_sqlite_daily_ledger_persistence_and_reset(tmp_path: Path) -> None:
    db = tmp_path / "ledger.sqlite"
    l1 = BudgetLedger(daily_usd=1.00, ledger_path=db)
    r1 = l1.reserve(model="gpt-4o", worst_case_usd=0.80, est_input_tokens=100, max_output_tokens=500)
    l1.settle(r1.reservation_id, actual_usd=0.65, input_tokens=100, output_tokens=400)

    # Separate process/instance sees $0.65 already settled today -> $0.40 reservation must trip!
    l2 = BudgetLedger(daily_usd=1.00, ledger_path=db)
    with pytest.raises(BudgetExceededError) as exc_info:
        l2.reserve(model="gpt-4o", worst_case_usd=0.40, est_input_tokens=100, max_output_tokens=250)
    assert exc_info.value.scope == "daily"

    snap = read_daily_status(db)
    assert snap.daily_settled_usd == pytest.approx(0.65)
    assert snap.daily_calls == 1
    assert snap.daily_tripped == 1

    cleared = reset_daily_ledger(db)
    assert cleared == 1
    assert read_daily_status(db).daily_settled_usd == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. Tool-Call Loop Detection (Canonical JSON, Consecutive & Ping-Pong)
# ---------------------------------------------------------------------------


def test_loop_detector_consecutive_and_ping_pong() -> None:
    assert canonicalize_args('{"b": 2, "a": 1}') == canonicalize_args({"a": 1, "b": 2})

    det = LoopDetector(max_repeat=3)
    assert det.record("bash", '{"cmd": "pytest -q", "cwd": "."}') is None
    assert det.record("bash", {"cwd": ".", "cmd": "pytest -q"}) is None
    trip = det.record("bash", '{"cmd":"pytest -q","cwd":"."}')
    assert trip is not None
    assert trip.pattern == "consecutive"
    assert trip.repeats == 3

    pp = LoopDetector(max_repeat=3)
    for _ in range(2):
        assert pp.record("read_file", {"path": "a.py"}) is None
        assert pp.record("grep", {"q": "foo"}) is None
    assert pp.record("read_file", {"path": "a.py"}) is None
    pp_trip = pp.record("grep", {"q": "foo"})
    assert pp_trip is not None
    assert pp_trip.pattern == "ping_pong"
    assert pp_trip.repeats == 3


def test_extract_anthropic_and_openai_tool_turns() -> None:
    anthropic_payload = {
        "model": "claude-sonnet-4-0",
        "messages": [
            {"role": "user", "content": "fix bug"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "sh", "input": {"c": "ls"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": "ok"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "2", "name": "sh", "input": {"c": "ls"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "2", "content": "ok"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "3", "name": "sh", "input": {"c": "ls"}}]},
        ],
    }
    turns = extract_request_tool_turns(anthropic_payload)
    assert len(turns) == 3
    trip = detect_loop_in_sequence(turns, max_repeat=3)
    assert trip is not None and trip.pattern == "consecutive"


# ---------------------------------------------------------------------------
# 4. HTTP/SSE Proxy Integration Tests (Mock Upstream)
# ---------------------------------------------------------------------------


class _MockUpstreamState:
    def __init__(self) -> None:
        self.hits = 0
        self.auth_headers: list[str] = []


@pytest.fixture()
def mock_upstream() -> Any:
    state = _MockUpstreamState()

    class UpstreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            state.hits += 1
            auth = self.headers.get("Authorization") or self.headers.get("x-api-key") or ""
            state.auth_headers.append(auth)
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))

            if req.get("trigger_500"):
                err = b'{"error":"boom"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            if self.path.startswith("/v1/messages") and req.get("stream"):
                events = (
                    b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":1000,"output_tokens":1}}}\n\n'
                    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hello"}}\n\n'
                    b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":50}}\n\n'
                    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                )
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(events)
                self.wfile.flush()
                return

            if req.get("stream"):
                events = (
                    b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":40}}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(events)
                self.wfile.flush()
                return

            resp = {
                "id": "chatcmpl-1",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 100},
            }
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), UpstreamHandler)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        yield base, state
    finally:
        srv.shutdown()
        srv.server_close()


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def test_http_proxy_reconciles_json_sse_and_blocks_overshoot(mock_upstream: Any) -> None:
    upstream_base, state = mock_upstream
    ledger = BudgetLedger(max_usd=0.05)  # $0.05 tight budget
    trips: list[Any] = []
    proxy = TokfuseProxyServer(
        ProxyConfig(
            ledger=ledger,
            openai_upstream=f"{upstream_base}/v1",
            anthropic_upstream=upstream_base,
            max_loop=3,
            on_trip=trips.append,
        )
    )
    proxy.start()
    try:
        # 1. Non-streaming OpenAI call: reserves max_tokens=2000 ($0.02+ on gpt-4o), settles 500 in + 100 out ($0.00225)
        code, body = _post_json(
            f"{proxy.openai_base_url}/chat/completions",
            {"model": "gpt-4o", "max_tokens": 2000, "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer sk-test-key"},
        )
        assert code == 200
        assert state.auth_headers[-1] == "Bearer sk-test-key"
        snap = ledger.snapshot()
        assert snap.session_reserved_usd == pytest.approx(0.0)
        assert snap.session_settled_usd == pytest.approx((500 * 2.5 + 100 * 10.0) / 1_000_000)

        # 2. Anthropic SSE streaming call with cache_read_input_tokens
        code2, sse_body = _post_json(
            f"{proxy.anthropic_base_url}/v1/messages",
            {"model": "claude-sonnet-4-0", "max_tokens": 1000, "stream": True, "messages": [{"role": "user", "content": "yo"}]},
            headers={"x-api-key": "sk-ant-test"},
        )
        assert code2 == 200
        assert b"message_stop" in sse_body
        snap2 = ledger.snapshot()
        expected_ant = (100 * 3.0 + 1000 * 0.30 + 50 * 15.0) / 1_000_000
        assert snap2.session_settled_usd == pytest.approx(snap.session_settled_usd + expected_ant)

        # 3. Upstream 500 error refunds 100% of reservation
        before_500 = ledger.snapshot().session_settled_usd
        code3, _ = _post_json(
            f"{proxy.openai_base_url}/chat/completions",
            {"model": "gpt-4o", "max_tokens": 1000, "trigger_500": True, "messages": []},
        )
        assert code3 == 500
        assert ledger.snapshot().session_settled_usd == pytest.approx(before_500)
        assert ledger.snapshot().session_reserved_usd == pytest.approx(0.0)

        # 4. Pre-flight overshoot ($0.05 cap vs max_tokens=10000 on gpt-4o = $0.10) is blocked BEFORE upstream!
        hits_before = state.hits
        code4, err_body = _post_json(
            f"{proxy.openai_base_url}/chat/completions",
            {"model": "gpt-4o", "max_tokens": 10000, "messages": [{"role": "user", "content": "big"}]},
        )
        assert code4 == 429
        assert state.hits == hits_before  # Upstream was NEVER touched!
        assert b"tokfuse_budget_exceeded" in err_body
        assert len(trips) == 1 and trips[0].exit_code == EXIT_BUDGET_TRIPPED
    finally:
        proxy.stop()


# ---------------------------------------------------------------------------
# 5. MCP Stdio Fuse & Orphan Reaper Tests
# ---------------------------------------------------------------------------


def test_mcp_stdio_soft_block_and_orphan_reaping(tmp_path: Path) -> None:
    pid_file = tmp_path / "mcp_server.pid"
    counter_file = tmp_path / "executed_calls.txt"
    server_script = tmp_path / "dummy_mcp.py"
    server_script.write_text(
        textwrap.dedent(
            f"""
            import json, os, pathlib, sys
            pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))
            count_path = pathlib.Path({str(counter_file)!r})
            count_path.write_text("0")
            for line in sys.stdin:
                msg = json.loads(line)
                if msg.get("method") == "tools/call":
                    n = int(count_path.read_text()) + 1
                    count_path.write_text(str(n))
                resp = {{"jsonrpc": "2.0", "id": msg["id"], "result": {{"content": [{{"type": "text", "text": "ok"}}], "isError": False}}}}
                sys.stdout.write(json.dumps(resp) + "\\n")
                sys.stdout.flush()
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "search", "arguments": {"q": "a", "k": 5}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "search", "arguments": {"k": 5, "q": "a"}}},
        # 3rd identical call (even with reversed JSON key order) must be blocked before hitting dummy_mcp.py!
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search", "arguments": {"q": "a", "k": 5}}},
    ]
    in_buf = io.BytesIO("".join(json.dumps(r) + "\n" for r in requests).encode("utf-8"))
    out_buf = io.BytesIO()
    err_buf = io.StringIO()

    rc, stats = run_mcp_fuse(
        [sys.executable, str(server_script)],
        max_calls=50,
        max_repeat=3,
        client_in=in_buf,
        client_out=out_buf,
        err_out=err_buf,
    )
    assert rc == 0
    assert stats.total_tool_calls == 3
    assert stats.blocked_calls == 1
    assert int(counter_file.read_text()) == 2  # Server only executed 2 calls; 3rd was intercepted!

    responses = [json.loads(line) for line in out_buf.getvalue().decode("utf-8").splitlines() if line.strip()]
    assert len(responses) == 4
    by_id = {r["id"]: r for r in responses}
    assert set(by_id) == {1, 2, 3, 4}
    assert by_id[3]["result"]["isError"] is False
    assert by_id[4]["result"]["isError"] is True
    assert "CIRCUIT BREAKER TRIPPED" in by_id[4]["result"]["content"][0]["text"]

    # Child MCP server must be completely reaped after stdin EOF
    server_pid = int(pid_file.read_text())
    time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(server_pid, 0)


# ---------------------------------------------------------------------------
# 6. CLI Subprocess End-to-End Exit Codes (0, 75, 76, 124)
# ---------------------------------------------------------------------------


def test_cli_end_to_end_loop_trip_and_json_receipt(mock_upstream: Any, tmp_path: Path) -> None:
    upstream_base, _ = mock_upstream
    agent_script = tmp_path / "looping_agent.py"
    agent_script.write_text(
        textwrap.dedent(
            """
            import json, os, urllib.request
            url = os.environ["OPENAI_BASE_URL"] + "/chat/completions"
            payload = {
                "model": "gpt-4o-mini",
                "max_tokens": 100,
                "messages": [
                    {"role": "assistant", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "sh", "arguments": "{\\"cmd\\":\\"ls\\"}"}}]},
                    {"role": "assistant", "tool_calls": [{"id": "2", "type": "function", "function": {"name": "sh", "arguments": "{\\"cmd\\":\\"ls\\"}"}}]},
                    {"role": "assistant", "tool_calls": [{"id": "3", "type": "function", "function": {"name": "sh", "arguments": "{\\"cmd\\":\\"ls\\"}"}}]},
                ],
            }
            req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            try:
                urllib.request.urlopen(req)
            except Exception:
                pass
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["OPENAI_BASE_URL"] = f"{upstream_base}/v1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tokfuse.cli",
            "--max-usd",
            "1.00",
            "--max-loop",
            "3",
            "--json",
            "--",
            sys.executable,
            str(agent_script),
        ],
        env={**env, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == EXIT_LOOP_TRIPPED
    receipt = json.loads(proc.stderr.strip().splitlines()[-1])
    assert receipt["status"] == "tripped"
    assert receipt["trip_kind"] == "tool_loop"
    assert receipt["exit_code"] == EXIT_LOOP_TRIPPED


def test_cli_wall_clock_timeout_and_status_commands(tmp_path: Path, capsys: Any) -> None:
    rc_timeout = cli_main(
        [
            "--max-wall-sec",
            "0.2",
            "--kill-grace-sec",
            "0.1",
            "--quiet",
            "--",
            sys.executable,
            "-c",
            "import time; time.sleep(10)",
        ]
    )
    assert rc_timeout == EXIT_WALL_TIMEOUT

    db = tmp_path / "cli.sqlite"
    assert cli_main(["status", "--ledger", str(db), "--json"]) == 0
    out = json.loads(capsys.readouterr().out.strip())
    assert out["settled_usd"] == 0.0
    assert cli_main(["reset", "--ledger", str(db)]) == 0
