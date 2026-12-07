"""Tests for the agent data models' validation rules."""

import pytest
from pydantic import ValidationError

from shortsforge.agents.models import LLMUsage, ReviewResult, Script, ScriptLine


def line(text: str = "A short spoken line.", keyword: str = "lava cave") -> dict[str, str]:
    return {"text": text, "visual_keyword": keyword}


def script_data(lines: int = 4, hashtags: int = 3) -> dict[str, object]:
    return {
        "title": "Title",
        "hook": "Hook",
        "lines": [line() for _ in range(lines)],
        "hashtags": [f"#tag{i}" for i in range(hashtags)],
    }


def test_valid_script() -> None:
    assert len(Script.model_validate(script_data()).lines) == 4


@pytest.mark.parametrize("count", [3, 7])
def test_line_count_out_of_range_rejected(count: int) -> None:
    with pytest.raises(ValidationError):
        Script.model_validate(script_data(lines=count))


@pytest.mark.parametrize("count", [2, 6])
def test_hashtag_count_out_of_range_rejected(count: int) -> None:
    with pytest.raises(ValidationError):
        Script.model_validate(script_data(hashtags=count))


def test_line_longer_than_15_words_rejected() -> None:
    with pytest.raises(ValidationError, match="1-15 words"):
        ScriptLine.model_validate(line(text=" ".join(["word"] * 16)))


def test_keyword_longer_than_3_words_rejected() -> None:
    with pytest.raises(ValidationError, match="1-3 words"):
        ScriptLine.model_validate(line(keyword="one two three four"))


@pytest.mark.parametrize("score", [0, 11])
def test_review_score_out_of_range_rejected(score: int) -> None:
    with pytest.raises(ValidationError):
        ReviewResult(feedback="ok", score=score)


def test_review_writes_feedback_before_score() -> None:
    assert list(ReviewResult.model_fields) == ["feedback", "score"]


def test_usage_rejects_negative_tokens() -> None:
    with pytest.raises(ValidationError):
        LLMUsage(model="m", input_tokens=-1, output_tokens=0, cost_usd=0)
