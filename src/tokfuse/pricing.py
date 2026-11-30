"""Built-in per-million-token pricing table and fail-closed model resolver."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelRate:
    """USD per 1,000,000 tokens."""

    input_per_1m: float
    output_per_1m: float
    cached_input_per_1m: float | None = None

    def cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float:
        billable_in = max(0, input_tokens - max(0, cached_input_tokens))
        cached_in = max(0, min(input_tokens, cached_input_tokens))
        cached_rate = (
            self.cached_input_per_1m
            if self.cached_input_per_1m is not None
            else self.input_per_1m * 0.25
        )
        total = (
            billable_in * self.input_per_1m
            + cached_in * cached_rate
            + max(0, output_tokens) * self.output_per_1m
        ) / 1_000_000.0
        return max(0.0, total)


class UnknownModelError(ValueError):
    """Raised when a request targets an unpriced model in fail-closed mode."""


# Prefix-ordered table (longer/more-specific prefixes matched first).
BUILTIN_RATES: tuple[tuple[str, ModelRate], ...] = (
    # OpenAI GPT-5 / GPT-4.1 / GPT-4o / o-series
    ("gpt-5-mini", ModelRate(0.25, 2.00, 0.025)),
    ("gpt-5-nano", ModelRate(0.05, 0.40, 0.005)),
    ("gpt-5-pro", ModelRate(15.00, 120.00, 3.75)),
    ("gpt-5", ModelRate(1.25, 10.00, 0.125)),
    ("gpt-4.1-mini", ModelRate(0.40, 1.60, 0.10)),
    ("gpt-4.1-nano", ModelRate(0.10, 0.40, 0.025)),
    ("gpt-4.1", ModelRate(2.00, 8.00, 0.50)),
    ("gpt-4o-mini", ModelRate(0.15, 0.60, 0.075)),
    ("gpt-4o", ModelRate(2.50, 10.00, 1.25)),
    ("o4-mini", ModelRate(1.10, 4.40, 0.275)),
    ("o3-mini", ModelRate(1.10, 4.40, 0.55)),
    ("o3-pro", ModelRate(20.00, 80.00, 5.00)),
    ("o3", ModelRate(2.00, 8.00, 0.50)),
    ("o1-mini", ModelRate(1.10, 4.40, 0.55)),
    ("o1", ModelRate(15.00, 60.00, 7.50)),
    ("codex-mini", ModelRate(1.50, 6.00, 0.375)),
    # Anthropic Claude 4.x / 3.x
    ("claude-opus-4", ModelRate(15.00, 75.00, 1.50)),
    ("claude-sonnet-4", ModelRate(3.00, 15.00, 0.30)),
    ("claude-haiku-4", ModelRate(1.00, 5.00, 0.10)),
    ("claude-3-7-sonnet", ModelRate(3.00, 15.00, 0.30)),
    ("claude-3-5-sonnet", ModelRate(3.00, 15.00, 0.30)),
    ("claude-3-5-haiku", ModelRate(0.80, 4.00, 0.08)),
    ("claude-3-opus", ModelRate(15.00, 75.00, 1.50)),
    ("claude-3-haiku", ModelRate(0.25, 1.25, 0.03)),
    # Google Gemini
    ("gemini-3-pro", ModelRate(2.00, 12.00, 0.50)),
    ("gemini-3-flash", ModelRate(0.30, 2.50, 0.075)),
    ("gemini-2.5-pro", ModelRate(1.25, 10.00, 0.3125)),
    ("gemini-2.5-flash-lite", ModelRate(0.10, 0.40, 0.025)),
    ("gemini-2.5-flash", ModelRate(0.30, 2.50, 0.075)),
    # DeepSeek / Qwen / Local zero-cost
    ("deepseek-reasoner", ModelRate(0.55, 2.19, 0.14)),
    ("deepseek-r1", ModelRate(0.55, 2.19, 0.14)),
    ("deepseek-chat", ModelRate(0.27, 1.10, 0.07)),
    ("deepseek-v3", ModelRate(0.27, 1.10, 0.07)),
    ("qwen3-coder", ModelRate(0.30, 1.20, 0.075)),
    ("ollama/", ModelRate(0.0, 0.0, 0.0)),
    ("local/", ModelRate(0.0, 0.0, 0.0)),
)

FALLBACK_UNKNOWN_RATE = ModelRate(input_per_1m=5.00, output_per_1m=20.00)


def normalize_model_name(model: str) -> str:
    """Strip OpenRouter/LiteLLM provider prefixes like 'anthropic/claude-sonnet-4'."""
    raw = model.strip().lower()
    if raw.startswith(("ollama/", "local/")):
        return raw
    if "/" in raw:
        _, _, tail = raw.rpartition("/")
        if tail:
            return tail
    return raw


def resolve_rate(
    model: str,
    *,
    override_in_per_1m: float | None = None,
    override_out_per_1m: float | None = None,
    allow_unknown: bool = False,
) -> ModelRate:
    """Resolve token pricing for a model name. Fails closed on unknown models by default."""
    if override_in_per_1m is not None or override_out_per_1m is not None:
        in_rate = override_in_per_1m if override_in_per_1m is not None else 0.0
        out_rate = override_out_per_1m if override_out_per_1m is not None else 0.0
        return ModelRate(input_per_1m=max(0.0, in_rate), output_per_1m=max(0.0, out_rate))

    norm = normalize_model_name(model)
    if not norm:
        if allow_unknown:
            return FALLBACK_UNKNOWN_RATE
        raise UnknownModelError(
            "Request omitted 'model'; pass --price-in/--price-out or --allow-unknown-model."
        )

    for prefix, rate in BUILTIN_RATES:
        if norm == prefix or norm.startswith(prefix):
            return rate

    if allow_unknown:
        return FALLBACK_UNKNOWN_RATE

    raise UnknownModelError(
        f"Unknown model '{model}'. Refusing unpriced call (fail-closed); "
        "set --price-in/--price-out or --allow-unknown-model."
    )
