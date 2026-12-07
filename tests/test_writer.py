"""Tests for the writer agent. The Anthropic client is always mocked: no network, no key."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from shortsforge.agents import writer
from shortsforge.agents.models import DraftScript, Script
from shortsforge.agents.pricing import compute_cost_usd
from shortsforge.agents.writer import (
    DEFAULT_WRITER_MODEL,
    ScriptGenerationError,
    build_prompt,
    write_script,
)

VALID_SCRIPT = Script.model_validate(
    {
        "title": "3 Minecraft Facts You Missed",
        "hook": "Creepers were a coding accident.",
        "lines": [
            {"text": "Notch mixed up the height and length of a pig.", "visual_keyword": "pixel pig"},
            {"text": "The result was a tall green mob that explodes.", "visual_keyword": "explosion"},
            {"text": "Endermen speak reversed English when they teleport.", "visual_keyword": "dark forest"},
            {"text": "Which fact surprised you most? Comment below.", "visual_keyword": "gaming setup"},
        ],
        "hashtags": ["#minecraft", "#gaming", "#shorts"],
    }
)


def make_response(script: Script | None, input_tokens: int = 1000, output_tokens: int = 500) -> SimpleNamespace:
    """Stand-in for the SDK's ParsedMessage with only the fields write_script reads."""
    return SimpleNamespace(
        parsed_output=script,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
        stop_reason="end_turn",
    )


def make_validation_error() -> ValidationError:
    """A real pydantic ValidationError, like the one messages.parse raises on bad JSON."""
    try:
        Script.model_validate({"title": "x", "hook": "y", "lines": [], "hashtags": []})
    except ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


@pytest.fixture(autouse=True)
def default_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WRITER_MODEL", raising=False)


def test_valid_output_returns_script_and_usage() -> None:
    client = MagicMock()
    client.messages.parse.return_value = make_response(VALID_SCRIPT)

    script, usage = write_script("3 Minecraft facts", client=client)

    assert script == VALID_SCRIPT
    assert usage.model == DEFAULT_WRITER_MODEL
    assert (usage.input_tokens, usage.output_tokens) == (1000, 500)
    client.messages.parse.assert_called_once()
    kwargs = client.messages.parse.call_args.kwargs
    assert kwargs["output_format"] is DraftScript  # enforces the 30-45 second word range
    assert type(script) is Script  # callers get a plain Script back
    assert kwargs["model"] == DEFAULT_WRITER_MODEL
    assert "3 Minecraft facts" in kwargs["messages"][0]["content"]


def test_invalid_then_valid_retries_once_with_error_feedback() -> None:
    client = MagicMock()
    client.messages.parse.side_effect = [make_validation_error(), make_response(VALID_SCRIPT)]

    script, _ = write_script("3 Minecraft facts", client=client)

    assert script == VALID_SCRIPT
    assert client.messages.parse.call_count == 2
    retry_prompt = client.messages.parse.call_args_list[1].kwargs["messages"][0]["content"]
    assert "did not pass validation" in retry_prompt


def test_missing_parsed_output_counts_as_invalid() -> None:
    client = MagicMock()
    client.messages.parse.side_effect = [make_response(None), make_response(VALID_SCRIPT)]

    script, usage = write_script("topic", client=client)

    assert script == VALID_SCRIPT
    assert usage.input_tokens == 2000  # tokens from both paid calls are counted


def test_invalid_twice_raises_clear_error() -> None:
    client = MagicMock()
    client.messages.parse.side_effect = [make_validation_error(), make_validation_error()]

    with pytest.raises(ScriptGenerationError, match="invalid script 2 times"):
        write_script("3 Minecraft facts", client=client)
    assert client.messages.parse.call_count == 2


def test_cost_is_computed_from_token_usage() -> None:
    client = MagicMock()
    client.messages.parse.return_value = make_response(VALID_SCRIPT, input_tokens=2_000_000, output_tokens=1_000_000)

    _, usage = write_script("topic", client=client)

    # claude-haiku-5-5: $0.10 per 1M input, $0.50 per 1M output -> 0.20 + 0.50
    assert usage.cost_usd == pytest.approx(0.70)


def test_model_comes_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WRITER_MODEL", "claude-sonnet-5-5")
    client = MagicMock()
    client.messages.parse.return_value = make_response(VALID_SCRIPT, 1_000_000, 0)

    _, usage = write_script("topic", client=client)

    assert client.messages.parse.call_args.kwargs["model"] == "claude-sonnet-5-5"
    assert usage.cost_usd == pytest.approx(2.00)


def test_feedback_is_added_to_prompt() -> None:
    prompt = build_prompt("3 Minecraft facts", feedback="The hook is too slow.")
    assert "3 Minecraft facts" in prompt
    assert "The hook is too slow." in prompt


def test_cli_without_api_key_exits_with_clear_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(writer, "load_dotenv", lambda: None)  # ignore a real .env on disk
    monkeypatch.setattr("sys.argv", ["writer", "3 Minecraft facts"])

    with pytest.raises(SystemExit) as exc_info:
        writer.main()

    assert exc_info.value.code == 1
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err


def test_rewrite_prompt_includes_previous_draft_and_feedback() -> None:
    prompt = build_prompt("topic", feedback="Cut the doubtful fact.", previous_script=VALID_SCRIPT)
    assert "Revise that\ndraft instead of starting over" in prompt
    assert VALID_SCRIPT.hook in prompt
    assert "Cut the doubtful fact." in prompt


def test_previous_script_is_passed_to_the_model() -> None:
    client = MagicMock()
    client.messages.parse.return_value = make_response(VALID_SCRIPT)

    write_script("topic", "Fix the hook.", VALID_SCRIPT, client=client)

    prompt = client.messages.parse.call_args.kwargs["messages"][0]["content"]
    assert VALID_SCRIPT.hook in prompt
    assert "Fix the hook." in prompt


def test_unknown_model_price_raises() -> None:
    with pytest.raises(ValueError, match="No price configured"):
        compute_cost_usd("claude-unknown", 10, 10)
