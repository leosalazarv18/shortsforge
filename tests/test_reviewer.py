"""Tests for the reviewer agent. The Anthropic client is always mocked."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from shortsforge.agents.models import ReviewResult, Script
from shortsforge.agents.reviewer import (
    DEFAULT_REVIEWER_MODEL,
    ReviewError,
    build_prompt,
    is_approved,
    review_script,
)


def make_response(review: ReviewResult | None, input_tokens: int = 800, output_tokens: int = 300) -> SimpleNamespace:
    return SimpleNamespace(
        parsed_output=review,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason="end_turn",
    )


def make_validation_error() -> ValidationError:
    try:
        ReviewResult.model_validate({"feedback": "x", "score": 42})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


@pytest.fixture(autouse=True)
def default_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REVIEWER_MODEL", raising=False)


def test_valid_review_returns_result_and_usage(valid_script: Script) -> None:
    client = MagicMock()
    client.messages.parse.return_value = make_response(ReviewResult(feedback="Strong hook.", score=8))

    review, usage = review_script("3 Minecraft facts", valid_script, client=client)

    assert review.score == 8
    assert usage.model == DEFAULT_REVIEWER_MODEL
    kwargs = client.messages.parse.call_args.kwargs
    assert kwargs["output_format"] is ReviewResult
    prompt = kwargs["messages"][0]["content"]
    assert "3 Minecraft facts" in prompt
    assert "Creepers were a coding accident." in prompt  # the script is in the prompt


def test_invalid_then_valid_retries(valid_script: Script) -> None:
    client = MagicMock()
    client.messages.parse.side_effect = [make_validation_error(), make_response(ReviewResult(feedback="ok", score=7))]

    review, _ = review_script("topic", valid_script, client=client)

    assert review.score == 7
    assert client.messages.parse.call_count == 2


def test_invalid_twice_raises_clear_error(valid_script: Script) -> None:
    client = MagicMock()
    client.messages.parse.side_effect = [make_validation_error(), make_validation_error()]

    with pytest.raises(ReviewError, match="invalid review 2 times"):
        review_script("topic", valid_script, client=client)


def test_model_comes_from_env(monkeypatch: pytest.MonkeyPatch, valid_script: Script) -> None:
    monkeypatch.setenv("REVIEWER_MODEL", "claude-sonnet-5-5")
    client = MagicMock()
    client.messages.parse.return_value = make_response(ReviewResult(feedback="ok", score=9), 1_000_000, 0)

    _, usage = review_script("topic", valid_script, client=client)

    assert usage.model == "claude-sonnet-5-5"
    assert usage.cost_usd == pytest.approx(2.00)


@pytest.mark.parametrize(("score", "approved"), [(6, False), (7, True), (10, True)])
def test_pass_threshold_is_seven(score: int, approved: bool) -> None:
    assert is_approved(ReviewResult(feedback="x", score=score)) is approved


def test_prompt_handles_dollar_signs_in_script(valid_script: Script) -> None:
    script = valid_script.model_copy(update={"title": "Speedrun for $5"})
    assert "Speedrun for $5" in build_prompt("topic", script)
