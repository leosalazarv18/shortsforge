"""Tests for the shared structured-call helper, with a tiny model and a mocked client."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ValidationError

from shortsforge.agents.llm import StructuredOutputError, call_structured, has_api_key


class Answer(BaseModel):
    value: int


def response(parsed: Answer | None, input_tokens: int = 100, output_tokens: int = 50) -> SimpleNamespace:
    return SimpleNamespace(
        parsed_output=parsed,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason="end_turn",
    )


def validation_error() -> ValidationError:
    try:
        Answer.model_validate({"value": "not a number"})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def test_returns_parsed_output_and_usage() -> None:
    client = MagicMock()
    client.messages.parse.return_value = response(Answer(value=42))

    answer, usage = call_structured(client, "claude-haiku-5-5", lambda err: "prompt", Answer)

    assert answer.value == 42
    assert (usage.model, usage.input_tokens, usage.output_tokens) == ("claude-haiku-5-5", 100, 50)
    assert client.messages.parse.call_args.kwargs["output_format"] is Answer


def test_retry_passes_previous_error_to_prompt() -> None:
    client = MagicMock()
    client.messages.parse.side_effect = [validation_error(), response(Answer(value=1))]
    seen_errors: list[str | None] = []

    def render(previous_error: str | None) -> str:
        seen_errors.append(previous_error)
        return "prompt"

    call_structured(client, "claude-haiku-5-5", render, Answer)

    assert seen_errors[0] is None
    assert seen_errors[1] is not None and "value" in seen_errors[1]


def test_raises_after_two_invalid_attempts() -> None:
    client = MagicMock()
    client.messages.parse.side_effect = [validation_error(), response(None)]

    with pytest.raises(StructuredOutputError, match="invalid Answer output 2 times"):
        call_structured(client, "claude-haiku-5-5", lambda err: "prompt", Answer)


def test_has_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert has_api_key() is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert has_api_key() is True
