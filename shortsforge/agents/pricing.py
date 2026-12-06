"""Per-model token prices and cost calculation, kept in one place."""

# USD per 1 million tokens: (input, output). Anthropic first-party API rates.
# Haiku 5.5 rates apply to prompts up to 100K tokens, which covers our scripts.
MODEL_PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def compute_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return the USD cost of a call. Raises ValueError for a model with no known price."""
    if model not in MODEL_PRICES_USD_PER_MTOK:
        known = ", ".join(sorted(MODEL_PRICES_USD_PER_MTOK))
        raise ValueError(f"No price configured for model '{model}'. Known models: {known}")
    input_price, output_price = MODEL_PRICES_USD_PER_MTOK[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000
