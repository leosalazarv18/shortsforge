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


def test_clip_orientation() -> None:
    from pathlib import Path

    from shortsforge.media.models import Clip

    portrait = Clip(keyword="k", path=Path("a.mp4"), source="generated", width=1080, height=1920, duration=5)
    landscape = portrait.model_copy(update={"width": 1920, "height": 1080})
    assert portrait.is_portrait is True
    assert landscape.is_portrait is False
