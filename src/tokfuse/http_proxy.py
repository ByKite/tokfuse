"""Local HTTP/1.1 & SSE pre-reservation and tool-loop circuit breaker proxy."""

from __future__ import annotations

import json
import math
import ssl
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPResponse, HTTPSConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .ledger import BudgetExceededError, BudgetLedger
from .loop_detector import (
    LoopDetector,
    detect_loop_in_sequence,
    extract_request_tool_turns,
)
from .pricing import ModelRate, UnknownModelError, resolve_rate

EXIT_BUDGET_TRIPPED = 75
EXIT_LOOP_TRIPPED = 76
EXIT_WALL_TIMEOUT = 124

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


@dataclass(frozen=True, slots=True)
class TripEvent:
    kind: str  # "budget" | "unknown_model" | "tool_loop" | "max_calls"
    exit_code: int
    message: str


@dataclass(slots=True)
class ProxyConfig:
    ledger: BudgetLedger
    openai_upstream: str = "https://api.openai.com/v1"
    anthropic_upstream: str = "https://api.anthropic.com"
    max_loop: int = 3
    max_calls: int | None = None
    default_max_tokens: int = 4096
    price_in_per_1m: float | None = None
    price_out_per_1m: float | None = None
    allow_unknown_model: bool = False
    upstream_timeout_sec: float = 300.0
    on_trip: Callable[[TripEvent], None] | None = None


def build_upstream_url(
    request_path: str,
    *,
    openai_upstream: str,
    anthropic_upstream: str,
) -> tuple[str, str]:
    """Map proxy path to (provider, full_upstream_url).

    Supports prefixed routes (/openai/..., /anthropic/...) injected by `tokfuse run`
    and direct routes (/v1/messages, /v1/chat/completions, /v1/responses).
    """
    parsed = urlsplit(request_path)
    path = parsed.path or "/"
    query = f"?{parsed.query}" if parsed.query else ""

    if path == "/anthropic" or path.startswith("/anthropic/"):
        sub = path[len("/anthropic") :] or "/"
        base = anthropic_upstream.rstrip("/")
        if base.endswith("/v1") and (sub == "/v1" or sub.startswith("/v1/")):
            sub = sub[3:] or "/"
        return "anthropic", f"{base}{sub}{query}"

    if path == "/openai" or path.startswith("/openai/"):
        sub = path[len("/openai") :] or "/"
        base = openai_upstream.rstrip("/")
        if base.endswith("/v1") and (sub == "/v1" or sub.startswith("/v1/")):
            sub = sub[3:] or "/"
        return "openai", f"{base}{sub}{query}"

    if path == "/v1/messages" or path.startswith("/v1/messages/"):
        base = anthropic_upstream.rstrip("/")
        sub = path[3:] if base.endswith("/v1") else path
        return "anthropic", f"{base}{sub}{query}"

    base = openai_upstream.rstrip("/")
    sub = path[3:] if (base.endswith("/v1") and path.startswith("/v1/")) else path
    return "openai", f"{base}{sub}{query}"


def is_generation_endpoint(method: str, request_path: str) -> bool:
    if method.upper() != "POST":
        return False
    clean = urlsplit(request_path).path.rstrip("/")
    return clean.endswith(("/chat/completions", "/responses", "/messages"))


def estimate_input_tokens(raw_body: bytes) -> int:
    # Conservative UTF-8 byte-to-token heuristic (~3.5 bytes/token + framing floor)
    return max(16, math.ceil(len(raw_body) / 3.5))


def extract_max_output_tokens(payload: dict[str, Any], *, default_max_tokens: int) -> int:
    for key in ("max_completion_tokens", "max_output_tokens", "max_tokens"):
        val = payload.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return max(1, default_max_tokens)


def compute_usage_cost(rate: ModelRate, usage_info: dict[str, int]) -> tuple[float, int, int]:
    """Compute exact USD cost from normalized usage counters."""
    in_tok = max(0, usage_info.get("input_tokens", 0))
    out_tok = max(0, usage_info.get("output_tokens", 0))
    cached_in = max(0, usage_info.get("cached_input_tokens", 0))
    anthropic_cache_write = max(0, usage_info.get("anthropic_cache_creation_tokens", 0))
    anthropic_cache_read = max(0, usage_info.get("anthropic_cache_read_tokens", 0))

    if anthropic_cache_write or anthropic_cache_read:
        # Anthropic reports uncached `input_tokens` separately from cache read/write buckets.
        cached_rate = (
            rate.cached_input_per_1m
            if rate.cached_input_per_1m is not None
            else rate.input_per_1m * 0.10
        )
        write_rate = rate.input_per_1m * 1.25
        usd = (
            in_tok * rate.input_per_1m
            + anthropic_cache_write * write_rate
            + anthropic_cache_read * cached_rate
            + out_tok * rate.output_per_1m
        ) / 1_000_000.0
        total_in = in_tok + anthropic_cache_write + anthropic_cache_read
        return max(0.0, usd), total_in, out_tok

    return rate.cost_usd(in_tok, out_tok, cached_in), in_tok, out_tok


def extract_json_usage(data: dict[str, Any]) -> dict[str, int] | None:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        resp_obj = data.get("response")
        if isinstance(resp_obj, dict):
            usage = resp_obj.get("usage")
    if not isinstance(usage, dict):
        return None

    # Anthropic Messages format
    if "cache_creation_input_tokens" in usage or "cache_read_input_tokens" in usage:
        return {
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "anthropic_cache_creation_tokens": int(usage.get("cache_creation_input_tokens") or 0),
            "anthropic_cache_read_tokens": int(usage.get("cache_read_input_tokens") or 0),
        }

    # OpenAI Chat Completions format
    if "prompt_tokens" in usage or "completion_tokens" in usage:
        details = usage.get("prompt_tokens_details")
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        return {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "cached_input_tokens": cached,
        }

    # OpenAI Responses / Anthropic basic input_tokens + output_tokens
    if "input_tokens" in usage or "output_tokens" in usage:
        details = usage.get("input_tokens_details")
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        return {
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "cached_input_tokens": cached,
        }

    return None


def extract_response_tool_calls(data: dict[str, Any]) -> list[tuple[str, Any]]:
    """Extract newly emitted tool calls from a non-streaming response."""
    calls: list[tuple[str, Any]] = []

    # OpenAI Responses `output`
    output = data.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict) and item.get("type") == "function_call":
                calls.append((str(item.get("name") or ""), item.get("arguments", {})))

    # OpenAI Chat `choices[0].message.tool_calls`
    choices = data.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict):
                        calls.append((str(fn.get("name") or ""), fn.get("arguments", {})))

    # Anthropic `content` blocks
    content = data.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append((str(block.get("name") or ""), block.get("input", {})))

    return calls


class SSEUsageAccumulator:
    """Incremental parser for OpenAI and Anthropic Server-Sent Events streams."""

    def __init__(self) -> None:
        self._buf = ""
        self.has_exact_usage = False
        self.usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
            "anthropic_cache_creation_tokens": 0,
            "anthropic_cache_read_tokens": 0,
        }
        self.delta_text_bytes = 0

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk.decode("utf-8", errors="replace")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._process_line(line.rstrip("\r"))

    def finish(self) -> None:
        if self._buf:
            self._process_line(self._buf.rstrip("\r"))
            self._buf = ""

    def _process_line(self, line: str) -> None:
        if not line.startswith("data:"):
            return
        payload_str = line[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            return
        try:
            evt = json.loads(payload_str)
        except json.JSONDecodeError:
            return
        if not isinstance(evt, dict):
            return

        # Anthropic `message_start` carries `message.usage`
        evt_type = evt.get("type")
        if evt_type == "message_start" and isinstance(evt.get("message"), dict):
            u = extract_json_usage(evt["message"])
            if u:
                self.has_exact_usage = True
                for k, v in u.items():
                    self.usage[k] = max(self.usage.get(k, 0), v)
            return

        # Anthropic `message_delta` carries cumulative `usage.output_tokens`
        if evt_type == "message_delta" and isinstance(evt.get("usage"), dict):
            out_tok = evt["usage"].get("output_tokens")
            if isinstance(out_tok, int):
                self.has_exact_usage = True
                self.usage["output_tokens"] = max(self.usage["output_tokens"], out_tok)
            return

        # OpenAI Chat final usage chunk or Responses `response.completed`
        u = extract_json_usage(evt)
        if u and (u.get("input_tokens", 0) > 0 or u.get("output_tokens", 0) > 0):
            self.has_exact_usage = True
            for k, v in u.items():
                self.usage[k] = max(self.usage.get(k, 0), v)

        # Fallback byte counter for OpenAI-compatible servers that omit streaming usage
        choices = evt.get("choices")
        if isinstance(choices, list):
            for ch in choices:
                delta = ch.get("delta") if isinstance(ch, dict) else None
                if isinstance(delta, dict):
                    content = delta.get("content")
                    if isinstance(content, str):
                        self.delta_text_bytes += len(content.encode("utf-8"))
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list):
                        self.delta_text_bytes += len(json.dumps(tcs).encode("utf-8"))


def _read_request_body(handler: BaseHTTPRequestHandler) -> bytes:
    te = (handler.headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        chunks: list[bytes] = []
        while True:
            size_line = handler.rfile.readline().strip()
            if not size_line:
                break
            chunk_size = int(size_line.split(b";", 1)[0], 16)
            if chunk_size == 0:
                handler.rfile.readline()
                break
            chunks.append(handler.rfile.read(chunk_size))
            handler.rfile.read(2)  # trailing CRLF
        return b"".join(chunks)

    length_hdr = handler.headers.get("Content-Length")
    if not length_hdr:
        return b""
    return handler.rfile.read(max(0, int(length_hdr)))


def _format_error_envelope(provider: str, err_type: str, message: str) -> bytes:
    if provider == "anthropic":
        body = {"type": "error", "error": {"type": err_type, "message": message}}
    else:
        body = {"error": {"message": message, "type": err_type, "code": err_type}}
    return json.dumps(body).encode("utf-8")


class TokfuseProxyServer:
    """Thread-safe local HTTP/SSE proxy enforcing atomic pre-reservation and loop breaking."""

    def __init__(self, config: ProxyConfig, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.config = config
        self._call_lock = threading.Lock()
        self._generation_calls = 0
        self._stateful_detector = LoopDetector(max_repeat=config.max_loop)
        self._trip_lock = threading.Lock()
        self.trip_event: TripEvent | None = None
        self._ssl_ctx = ssl.create_default_context()

        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return  # Silent; never log paths or headers unless tripped.

            def do_GET(self) -> None:
                outer._handle(self, "GET")

            def do_POST(self) -> None:
                outer._handle(self, "POST")

            def do_DELETE(self) -> None:
                outer._handle(self, "DELETE")

            def do_PUT(self) -> None:
                outer._handle(self, "PUT")

            def do_OPTIONS(self) -> None:
                outer._handle(self, "OPTIONS")

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def host(self) -> str:
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def openai_base_url(self) -> str:
        return f"http://{self.host}:{self.port}/openai/v1"

    @property
    def anthropic_base_url(self) -> str:
        return f"http://{self.host}:{self.port}/anthropic"

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="tokfuse-http-proxy",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.config.ledger.refund_all_active()

    def _record_trip(self, event: TripEvent) -> None:
        should_notify = False
        with self._trip_lock:
            if self.trip_event is None:
                self.trip_event = event
                should_notify = True
        if should_notify and self.config.on_trip is not None:
            self.config.on_trip(event)

    def _reject(
        self,
        handler: BaseHTTPRequestHandler,
        *,
        provider: str,
        status: int,
        err_type: str,
        event: TripEvent,
    ) -> None:
        body = _format_error_envelope(provider, err_type, f"[tokfuse] {event.message}")
        handler.close_connection = True
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body)
        handler.wfile.flush()
        self._record_trip(event)

    def _handle(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        provider, upstream_url = build_upstream_url(
            handler.path,
            openai_upstream=self.config.openai_upstream,
            anthropic_upstream=self.config.anthropic_upstream,
        )
        body = _read_request_body(handler)
        is_gen = is_generation_endpoint(method, handler.path)

        rate: ModelRate | None = None
        reservation_id: str | None = None
        est_in_tokens = 0
        payload: dict[str, Any] = {}

        if is_gen:
            try:
                parsed_json = json.loads(body.decode("utf-8")) if body else {}
                payload = parsed_json if isinstance(parsed_json, dict) else {}
            except json.JSONDecodeError:
                payload = {}

            # 1. Max calls check
            with self._call_lock:
                self._generation_calls += 1
                call_num = self._generation_calls
            if self.config.max_calls is not None and call_num > self.config.max_calls:
                self._reject(
                    handler,
                    provider=provider,
                    status=429,
                    err_type="tokfuse_max_calls_exceeded",
                    event=TripEvent(
                        kind="max_calls",
                        exit_code=EXIT_LOOP_TRIPPED,
                        message=f"Call #{call_num} exceeds --max-calls {self.config.max_calls}.",
                    ),
                )
                return

            # 2. Causal tool-call loop check on outbound message history
            if self.config.max_loop > 1:
                turns = extract_request_tool_turns(payload)
                trip = detect_loop_in_sequence(turns, max_repeat=self.config.max_loop)
                if trip is None and payload.get("previous_response_id") and len(turns) <= 1:
                    with self._call_lock:
                        trip = detect_loop_in_sequence(
                            self._stateful_detector._history,
                            max_repeat=self.config.max_loop,
                        )
                if trip is not None:
                    self._reject(
                        handler,
                        provider=provider,
                        status=429,
                        err_type="tokfuse_loop_detected",
                        event=TripEvent(
                            kind="tool_loop",
                            exit_code=EXIT_LOOP_TRIPPED,
                            message=(
                                f"Tool-call loop tripped ({trip.pattern}, {trip.repeats}x): "
                                f"{trip.tool_summary}"
                            ),
                        ),
                    )
                    return

            # 3. Fail-closed pricing & atomic pre-flight reservation
            model_name = str(payload.get("model") or "")
            try:
                rate = resolve_rate(
                    model_name,
                    override_in_per_1m=self.config.price_in_per_1m,
                    override_out_per_1m=self.config.price_out_per_1m,
                    allow_unknown=self.config.allow_unknown_model,
                )
            except UnknownModelError as exc:
                self._reject(
                    handler,
                    provider=provider,
                    status=429,
                    err_type="tokfuse_unknown_model",
                    event=TripEvent(
                        kind="unknown_model",
                        exit_code=EXIT_BUDGET_TRIPPED,
                        message=str(exc),
                    ),
                )
                return

            est_in_tokens = estimate_input_tokens(body)
            max_out_tokens = extract_max_output_tokens(
                payload, default_max_tokens=self.config.default_max_tokens
            )
            worst_case_usd = rate.cost_usd(est_in_tokens, max_out_tokens)

            try:
                res = self.config.ledger.reserve(
                    model=model_name or "<unknown>",
                    worst_case_usd=worst_case_usd,
                    est_input_tokens=est_in_tokens,
                    max_output_tokens=max_out_tokens,
                )
                reservation_id = res.reservation_id
            except BudgetExceededError as exc:
                self._reject(
                    handler,
                    provider=provider,
                    status=429,
                    err_type="tokfuse_budget_exceeded",
                    event=TripEvent(
                        kind="budget",
                        exit_code=EXIT_BUDGET_TRIPPED,
                        message=str(exc),
                    ),
                )
                return

        # 4. Forward upstream and reconcile reservation on completion
        settled = False
        try:
            settled = self._forward_and_reconcile(
                handler,
                method=method,
                upstream_url=upstream_url,
                body=body,
                rate=rate,
                reservation_id=reservation_id,
                est_in_tokens=est_in_tokens,
                track_stateful=bool(payload.get("previous_response_id") or "/responses" in handler.path),
            )
        finally:
            if reservation_id is not None and not settled:
                self.config.ledger.settle(reservation_id, actual_usd=0.0)

    def _open_upstream(self, parsed_url: Any) -> HTTPConnection:
        host = parsed_url.hostname or "127.0.0.1"
        if parsed_url.scheme == "https":
            port = parsed_url.port or 443
            return HTTPSConnection(
                host,
                port,
                timeout=self.config.upstream_timeout_sec,
                context=self._ssl_ctx,
            )
        port = parsed_url.port or 80
        return HTTPConnection(host, port, timeout=self.config.upstream_timeout_sec)

    def _forward_and_reconcile(
        self,
        handler: BaseHTTPRequestHandler,
        *,
        method: str,
        upstream_url: str,
        body: bytes,
        rate: ModelRate | None,
        reservation_id: str | None,
        est_in_tokens: int,
        track_stateful: bool,
    ) -> bool:
        target = urlsplit(upstream_url)
        target_path = target.path or "/"
        if target.query:
            target_path = f"{target_path}?{target.query}"

        out_headers: dict[str, str] = {}
        for k, v in handler.headers.items():
            lk = k.lower()
            if lk in HOP_BY_HOP_HEADERS or lk == "accept-encoding":
                continue
            out_headers[k] = v
        out_headers["Host"] = target.netloc
        out_headers["Accept-Encoding"] = "identity"
        if body:
            out_headers["Content-Length"] = str(len(body))

        conn = self._open_upstream(target)
        try:
            conn.request(method, target_path, body=body if body else None, headers=out_headers)
            resp: HTTPResponse = conn.getresponse()
            content_type = (resp.getheader("Content-Type") or "").lower()
            is_sse = "text/event-stream" in content_type and resp.status < 400

            if is_sse:
                handler.close_connection = True
                handler.send_response(resp.status)
                for hk, hv in resp.getheaders():
                    if hk.lower() in HOP_BY_HOP_HEADERS:
                        continue
                    handler.send_header(hk, hv)
                handler.send_header("Connection", "close")
                handler.end_headers()

                acc = SSEUsageAccumulator()
                try:
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                        if not chunk:
                            break
                        acc.feed(chunk)
                        handler.wfile.write(chunk)
                        handler.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    acc.finish()
                    if reservation_id is not None and rate is not None:
                        if acc.has_exact_usage:
                            actual_usd, in_t, out_t = compute_usage_cost(rate, acc.usage)
                        else:
                            est_out = max(0, math.ceil(acc.delta_text_bytes / 3.8))
                            actual_usd = rate.cost_usd(est_in_tokens, est_out)
                            in_t, out_t = est_in_tokens, est_out
                        self.config.ledger.settle(
                            reservation_id,
                            actual_usd=actual_usd,
                            input_tokens=in_t,
                            output_tokens=out_t,
                        )
                return True

            resp_body = resp.read()
            handler.close_connection = True
            handler.send_response(resp.status)
            for hk, hv in resp.getheaders():
                if hk.lower() in HOP_BY_HOP_HEADERS:
                    continue
                handler.send_header(hk, hv)
            handler.send_header("Content-Length", str(len(resp_body)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            if resp_body:
                handler.wfile.write(resp_body)
            handler.wfile.flush()

            if reservation_id is not None and rate is not None:
                if resp.status >= 400:
                    self.config.ledger.settle(reservation_id, actual_usd=0.0)
                else:
                    actual_usd = rate.cost_usd(est_in_tokens, 0)
                    in_t, out_t = est_in_tokens, 0
                    try:
                        parsed_resp = json.loads(resp_body.decode("utf-8"))
                    except json.JSONDecodeError:
                        parsed_resp = None
                    if isinstance(parsed_resp, dict):
                        usage_info = extract_json_usage(parsed_resp)
                        if usage_info is not None:
                            actual_usd, in_t, out_t = compute_usage_cost(rate, usage_info)
                        if track_stateful:
                            new_calls = extract_response_tool_calls(parsed_resp)
                            with self._call_lock:
                                for cname, cargs in new_calls:
                                    self._stateful_detector.record(cname, cargs)
                    self.config.ledger.settle(
                        reservation_id,
                        actual_usd=actual_usd,
                        input_tokens=in_t,
                        output_tokens=out_t,
                    )
            return True
        except OSError as exc:
            err_payload = _format_error_envelope(
                "openai",
                "tokfuse_upstream_error",
                f"[tokfuse] Upstream connection error: {exc}",
            )
            try:
                handler.close_connection = True
                handler.send_response(502)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(err_payload)))
                handler.send_header("Connection", "close")
                handler.end_headers()
                handler.wfile.write(err_payload)
                handler.wfile.flush()
            except OSError:
                pass
            if reservation_id is not None:
                self.config.ledger.settle(reservation_id, actual_usd=0.0)
            return True
        finally:
            conn.close()
