"""Deterministic tool-call fingerprinter and loop detector (consecutive + ping-pong cycles)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class LoopTrip:
    pattern: str  # "consecutive" | "ping_pong"
    tool_summary: str
    repeats: int


def canonicalize_args(raw_args: Any) -> str:
    """Normalize JSON arguments (dict or JSON string) so key order never hides identical calls."""
    parsed = raw_args
    if isinstance(raw_args, (bytes, bytearray)):
        raw_args = raw_args.decode("utf-8", errors="replace")
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            parsed = {}
        else:
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return stripped
    try:
        return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except TypeError:
        return repr(parsed)


def fingerprint_call(tool_name: str, raw_args: Any) -> tuple[str, str]:
    """Return (fingerprint_hex, human_readable_label)."""
    name = (tool_name or "<unnamed>").strip()
    canon = canonicalize_args(raw_args)
    digest = hashlib.sha256(f"{name}\0{canon}".encode()).hexdigest()[:16]
    preview = canon if len(canon) <= 80 else f"{canon[:77]}..."
    return digest, f"{name}({preview})"


def fingerprint_turn_calls(calls: list[tuple[str, Any]]) -> tuple[str, str] | None:
    """Fingerprint a batch of tool calls emitted in a single assistant turn."""
    if not calls:
        return None
    items = [fingerprint_call(name, args) for name, args in calls]
    combined = "|".join(fp for fp, _ in items)
    digest = hashlib.sha256(combined.encode()).hexdigest()[:16]
    labels = ", ".join(lbl for _, lbl in items[:2])
    if len(items) > 2:
        labels = f"{labels} (+{len(items) - 2} more)"
    return digest, labels


def detect_loop_in_sequence(
    items: list[tuple[str, str]],
    *,
    max_repeat: int,
) -> LoopTrip | None:
    """Detect N consecutive identical calls (A->A->A) or N ping-pong cycles (A->B->A->B->A->B)."""
    if max_repeat <= 1 or len(items) < max_repeat:
        return None

    # 1. Consecutive identical streak at the tail: A, A, ..., A (length >= max_repeat)
    tail_fp, tail_label = items[-1]
    streak = 0
    for fp, _ in reversed(items):
        if fp == tail_fp:
            streak += 1
        else:
            break
    if streak >= max_repeat:
        return LoopTrip(pattern="consecutive", tool_summary=tail_label, repeats=streak)

    # 2. Two-step ping-pong cycle at the tail: (A, B) repeated max_repeat times (length >= 2 * max_repeat)
    window = 2 * max_repeat
    if len(items) >= window:
        sub = items[-window:]
        fp_a, lbl_a = sub[0]
        fp_b, lbl_b = sub[1]
        if fp_a != fp_b and all(
            sub[idx][0] == (fp_a if idx % 2 == 0 else fp_b) for idx in range(window)
        ):
            return LoopTrip(
                pattern="ping_pong",
                tool_summary=f"{lbl_a} <-> {lbl_b}",
                repeats=max_repeat,
            )

    return None


class LoopDetector:
    """Stateful detector used for stdio MCP `tools/call` streams and stateful Responses chains."""

    def __init__(self, *, max_repeat: int = 3) -> None:
        self.max_repeat = max_repeat
        self._history: list[tuple[str, str]] = []

    @property
    def total_calls(self) -> int:
        return len(self._history)

    def record(self, tool_name: str, raw_args: Any) -> LoopTrip | None:
        entry = fingerprint_call(tool_name, raw_args)
        self._history.append(entry)
        return detect_loop_in_sequence(self._history, max_repeat=self.max_repeat)


def extract_request_tool_turns(payload: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract ordered assistant tool-call turn fingerprints from OpenAI or Anthropic request JSON."""
    turns: list[tuple[str, str]] = []

    # OpenAI Chat Completions & Anthropic Messages both carry `messages: [...]`
    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            turn_calls: list[tuple[str, Any]] = []

            # OpenAI format: assistant.tool_calls = [{"function": {"name": ..., "arguments": ...}}]
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        turn_calls.append((str(fn.get("name") or ""), fn.get("arguments", {})))

            # Legacy OpenAI function_call
            fn_call = msg.get("function_call")
            if isinstance(fn_call, dict):
                turn_calls.append((str(fn_call.get("name") or ""), fn_call.get("arguments", {})))

            # Anthropic format: assistant.content = [{"type": "tool_use", "name": ..., "input": {...}}]
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        turn_calls.append((str(block.get("name") or ""), block.get("input", {})))

            fp = fingerprint_turn_calls(turn_calls)
            if fp is not None:
                turns.append(fp)

    # OpenAI Responses API format: `input: [{"type": "function_call", "name": ..., "arguments": ...}]`
    resp_input = payload.get("input")
    if isinstance(resp_input, list):
        for item in resp_input:
            if isinstance(item, dict) and item.get("type") == "function_call":
                fp = fingerprint_turn_calls(
                    [(str(item.get("name") or ""), item.get("arguments", {}))]
                )
                if fp is not None:
                    turns.append(fp)

    return turns
