"""Tests for the agent data models' validation rules."""

import pytest
from pydantic import ValidationError

from shortsforge.agents.models import (
    MAX_SPOKEN_WORDS,
    MIN_SPOKEN_WORDS,
    DraftScript,
    LLMUsage,
    ReviewResult,
    Script,
    ScriptLine,
)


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


@pytest.mark.parametrize("count", [3, 9])
def test_line_count_out_of_range_rejected(count: int) -> None:
    with pytest.raises(ValidationError):
        Script.model_validate(script_data(lines=count))


@pytest.mark.parametrize("count", [2, 6])
def test_hashtag_count_out_of_range_rejected(count: int) -> None:
    with pytest.raises(ValidationError):
        Script.model_validate(script_data(hashtags=count))


def test_line_longer_than_18_words_rejected() -> None:
    with pytest.raises(ValidationError, match="1-18 words"):
        ScriptLine.model_validate(line(text=" ".join(["word"] * 19)))


def spoken_script(words: int) -> dict[str, object]:
    """A script whose hook plus 8 lines total `words` words, spread evenly (each part <= 18 words)."""
    per_part, extra = divmod(words, 9)
    parts = [" ".join(["word"] * (per_part + (i < extra))) for i in range(9)]
    data = script_data(lines=8)
    data["hook"] = parts[0]
    data["lines"] = [line(text) for text in parts[1:]]
    return data


def test_spoken_word_count_covers_hook_and_lines() -> None:
    assert Script.model_validate(spoken_script(110)).spoken_word_count == 110


@pytest.mark.parametrize("words", [MIN_SPOKEN_WORDS, MAX_SPOKEN_WORDS])
def test_draft_within_spoken_range_accepted(words: int) -> None:
    assert DraftScript.model_validate(spoken_script(words)).spoken_word_count == words


@pytest.mark.parametrize("words", [MIN_SPOKEN_WORDS - 1, MAX_SPOKEN_WORDS + 1])
def test_draft_outside_spoken_range_rejected_with_count(words: int) -> None:
    with pytest.raises(ValidationError, match=f"got {words}"):
        DraftScript.model_validate(spoken_script(words))


def test_short_saved_script_still_loads_as_script() -> None:
    assert Script.model_validate(script_data()).spoken_word_count < MIN_SPOKEN_WORDS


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
