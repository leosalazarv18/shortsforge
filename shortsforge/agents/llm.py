"""Shared Claude call used by every agent: structured output, one retry, cost tracking."""

import os
from collections.abc import Callable
from typing import TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from shortsforge.agents.models import LLMUsage
from shortsforge.agents.pricing import compute_cost_usd

MAX_ATTEMPTS = 2  # first try + one retry
MAX_TOKENS = 16000
MISSING_KEY_MESSAGE = "Error: ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.\n"

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when the model fails to return valid structured output after all attempts."""


def has_api_key() -> bool:
    """True if an Anthropic API key is available in the environment."""
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def call_structured(
    client: anthropic.Anthropic,
    model: str,
    render_prompt: Callable[[str | None], str],
    output_format: type[T],
) -> tuple[T, LLMUsage]:
    """Call Claude and return its reply parsed into `output_format`, with usage and cost.

    `render_prompt(previous_error)` builds the user prompt; on a retry it receives the
    validation error from the failed attempt so the model can correct itself.
    """
    input_tokens = 0
    output_tokens = 0
    last_error = ""

    for _ in range(MAX_ATTEMPTS):
        try:
            response = client.messages.parse(
                model=model,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": render_prompt(last_error or None)}],
                output_format=output_format,
            )
        except ValidationError as exc:
            # The SDK validates client-side and raises before returning the response,
            # so the tokens of this failed call are missing from the usage total.
            last_error = str(exc)
            continue

        input_tokens += response.usage.input_tokens
        output_tokens += response.usage.output_tokens
        parsed = response.parsed_output
        if parsed is not None:
            usage = LLMUsage(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=compute_cost_usd(model, input_tokens, output_tokens),
            )
            return parsed, usage
        last_error = f"No JSON in the response (stop_reason={response.stop_reason})."

    raise StructuredOutputError(
        f"Model {model} returned invalid {output_format.__name__} output {MAX_ATTEMPTS} times. "
        f"Last error:\n{last_error}"
    )
