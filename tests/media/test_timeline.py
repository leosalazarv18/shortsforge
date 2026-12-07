"""Tests for building the clip timeline from word timings."""

from pathlib import Path

import pytest

from shortsforge.agents.models import Script
from shortsforge.media.models import Captions, CaptionWord, Clip
from shortsforge.media.timeline import TAIL_SECONDS, TimelineError, build_timeline, line_start_times
from shortsforge.media.tts import narration_text


def captions_for(script: Script, seconds_per_word: float = 0.4) -> Captions:
    """Evenly timed captions for exactly the script's words."""
    words = [
        CaptionWord(text=w, start=i * seconds_per_word, end=(i + 1) * seconds_per_word)
        for i, w in enumerate(narration_text(script).split())
    ]
    return Captions(words=words, chunks=[], audio_duration=words[-1].end + 0.2)


def clips_for(script: Script) -> list[Clip]:
    return [
        Clip(keyword=line.visual_keyword, path=Path(f"{i}.mp4"), source="generated", width=1080, height=1920, duration=8)
        for i, line in enumerate(script.lines)
    ]


def test_line_starts_follow_word_timings(valid_script: Script) -> None:
    captions = captions_for(valid_script)
    hook_words = len(valid_script.hook.split())

    starts = line_start_times(valid_script, captions)

    assert len(starts) == len(valid_script.lines)
    assert starts[0] == pytest.approx(hook_words * 0.4)  # line 1 starts right after the hook
    assert starts == sorted(starts)


def test_timeline_covers_the_whole_narration_without_gaps(valid_script: Script) -> None:
    captions = captions_for(valid_script)

    segments = build_timeline(valid_script, captions, clips_for(valid_script))

    assert segments[0].start == 0.0  # the first clip also covers the hook
    assert segments[-1].end == pytest.approx(captions.audio_duration + TAIL_SECONDS)
    for earlier, later in zip(segments, segments[1:], strict=False):
        assert earlier.end == later.start
    assert [s.clip.keyword for s in segments] == [line.visual_keyword for line in valid_script.lines]


def test_captions_from_another_script_are_rejected(valid_script: Script) -> None:
    captions = captions_for(valid_script)
    captions.words = captions.words[:-2]

    with pytest.raises(TimelineError, match="re-run narrate"):
        build_timeline(valid_script, captions, clips_for(valid_script))


def test_wrong_number_of_clips_is_rejected(valid_script: Script) -> None:
    with pytest.raises(TimelineError, match="re-run the clips step"):
        build_timeline(valid_script, captions_for(valid_script), clips_for(valid_script)[:-1])
