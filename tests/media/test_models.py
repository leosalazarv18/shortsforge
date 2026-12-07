"""Tests for the media data models."""

import pytest
from pydantic import ValidationError

from shortsforge.media.models import CaptionChunk, CaptionWord


def test_word_with_valid_timing() -> None:
    word = CaptionWord(text="Creepers", start=0.0, end=0.42)
    assert word.end - word.start == pytest.approx(0.42)


def test_end_before_start_rejected() -> None:
    with pytest.raises(ValidationError, match="before start"):
        CaptionChunk(text="oops", start=2.0, end=1.0)


def test_negative_time_rejected() -> None:
    with pytest.raises(ValidationError):
        CaptionWord(text="x", start=-0.1, end=0.5)
