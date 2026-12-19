"""USD per million tokens. The API returns token counts, never dollars, so a cost is always
tokens-from-the-response times this table. Verified against
https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-19 (the page shows no
last-updated date; re-check it before quoting a cost). Standard (non-batch, non-fast,
global-inference) rates; neither model has a prompt-length surcharge on that page."""

from __future__ import annotations

PRICE_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
PRICE_CHECKED = "2026-12-19"

# model id: (input, output, cache_read)
PRICES_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
}


def cost_usd(
    model: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None = 0,
    cache_creation_tokens: int | None = 0,
) -> float | None:
    """None whenever the cost cannot be computed honestly: unknown model, missing usage, or cache
    writes (their price depends on the TTL, which this prototype does not use)."""
    if model not in PRICES_PER_MTOK or input_tokens is None or output_tokens is None:
        return None
    if cache_creation_tokens:
        return None
    p_in, p_out, p_cache = PRICES_PER_MTOK[model]
    total = input_tokens * p_in + output_tokens * p_out + (cache_read_tokens or 0) * p_cache
    return round(total / 1_000_000, 6)
