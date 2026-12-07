"""Tests for the captions step. faster-whisper is replaced by a fake model: no download."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from shortsforge.media.captions import (
    CaptionError,
    align_to_script,
    format_srt_time,
    group_words,
    make_captions,
    to_srt,
    transcribe_words,
)
from shortsforge.media.models import CaptionChunk, CaptionWord


class FakeWhisper:
    """Returns canned segments like faster_whisper.WhisperModel.transcribe does."""

    def __init__(self, words: list[tuple[str, float, float]], duration: float = 3.0) -> None:
        self.words = words
        self.duration = duration
        self.kwargs: dict[str, Any] = {}

    def transcribe(self, audio: str, **kwargs: Any) -> tuple[list[SimpleNamespace], SimpleNamespace]:
        self.kwargs = kwargs
        whisper_words = [SimpleNamespace(word=w, start=s, end=e, probability=0.9) for w, s, e in self.words]
        segments = [SimpleNamespace(words=whisper_words[:2]), SimpleNamespace(words=whisper_words[2:])]
        return segments, SimpleNamespace(duration=self.duration)


def words(*items: tuple[str, float, float]) -> list[CaptionWord]:
    return [CaptionWord(text=t, start=s, end=e) for t, s, e in items]


def test_transcribe_collects_words_across_segments_and_strips_spaces() -> None:
    model = FakeWhisper([(" Creepers", 0.0, 0.5), (" were", 0.5, 0.7), (" accidents.", 0.7, 1.4)], duration=1.6)

    result, duration = transcribe_words(Path("voice.mp3"), model=model)

    assert [w.text for w in result] == ["Creepers", "were", "accidents."]
    assert duration == pytest.approx(1.6)
    assert model.kwargs["word_timestamps"] is True
    assert model.kwargs["vad_filter"] is True  # skip silence, where Whisper invents words
    assert "initial_prompt" not in model.kwargs  # a prompt can be echoed back as fake words


def test_align_drops_invented_trailing_words() -> None:
    # Like the real GTA run: the narration, then words Whisper made up on the final silence.
    heard = words(("Rewatch", 0.0, 0.4), ("it", 0.4, 0.5), ("now.", 0.5, 0.9),
                  ("The", 0.9, 0.9), ("first", 0.9, 0.9), ("trailer.", 0.9, 0.9))  # fmt: skip

    aligned, dropped = align_to_script(heard, "Rewatch it now.", duration=1.0)

    assert [w.text for w in aligned] == ["Rewatch", "it", "now."]
    assert dropped == 3
    assert aligned[-1].end == pytest.approx(0.9)


def test_align_uses_script_spelling_for_misheard_words() -> None:
    heard = words(("Leonidas", 0.0, 0.6), ("is", 0.6, 0.8), ("Florida", 0.8, 1.4))

    aligned, dropped = align_to_script(heard, "Leonida is Florida.", duration=1.5)

    assert [w.text for w in aligned] == ["Leonida", "is", "Florida."]  # script text and punctuation
    assert (aligned[0].start, aligned[0].end) == (0.0, 0.6)  # Whisper's timing kept
    assert dropped == 0


def test_align_fills_a_word_whisper_missed_from_its_neighbours() -> None:
    heard = words(("GTA", 0.0, 0.4), ("is", 1.0, 1.2), ("huge", 1.2, 1.6))

    aligned, _ = align_to_script(heard, "GTA six is huge", duration=2.0)

    assert [w.text for w in aligned] == ["GTA", "six", "is", "huge"]
    assert (aligned[1].start, aligned[1].end) == pytest.approx((0.4, 1.0))  # the gap it was spoken in


def test_align_shares_time_when_word_counts_differ() -> None:
    heard = words(("GTA6", 0.0, 1.0), ("rocks", 1.0, 1.5))

    aligned, _ = align_to_script(heard, "GTA VI rocks", duration=1.5)

    assert [w.text for w in aligned] == ["GTA", "VI", "rocks"]
    assert (aligned[0].start, aligned[0].end, aligned[1].start, aligned[1].end) == pytest.approx((0, 0.5, 0.5, 1.0))


def test_aligned_words_never_go_backwards_in_time() -> None:
    heard = words(("a", 0.0, 0.5), ("b", 0.4, 0.6), ("c", 0.3, 0.9))  # Whisper timings can overlap
    aligned, _ = align_to_script(heard, "a b c", duration=1.0)
    for earlier, later in zip(aligned, aligned[1:], strict=False):
        assert later.start >= earlier.end


def test_group_words_splits_at_max_words() -> None:
    chunks = group_words(words(("a", 0, 1), ("b", 1, 2), ("c", 2, 3), ("d", 3, 4)), max_words=3)
    assert [c.text for c in chunks] == ["a b c", "d"]
    assert (chunks[0].start, chunks[0].end) == (0, 3)


def test_group_words_never_crosses_a_sentence_end() -> None:
    chunks = group_words(words(("Boom.", 0, 1), ("Next", 1, 2), ("line", 2, 3)))
    assert [c.text for c in chunks] == ["Boom.", "Next line"]


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00:00,000"), (1.2345, "00:00:01,234"), (61.5, "00:01:01,500"), (3725.007, "01:02:05,007")],
)
def test_format_srt_time(seconds: float, expected: str) -> None:
    assert format_srt_time(seconds) == expected


def test_to_srt_format() -> None:
    srt = to_srt([CaptionChunk(text="Hello gamers", start=0, end=0.8), CaptionChunk(text="Boom.", start=0.8, end=1.5)])
    assert srt == "1\n00:00:00,000 --> 00:00:00,800\nHello gamers\n\n2\n00:00:00,800 --> 00:00:01,500\nBoom.\n"


def test_make_captions_writes_srt_with_script_text(tmp_path: Path) -> None:
    model = FakeWhisper([("Leonidas", 0.0, 0.6), ("is", 0.6, 0.8), ("Florida.", 0.8, 1.5), ("Bye.", 1.5, 1.5)])
    srt_path = tmp_path / "out" / "captions.srt"

    captions = make_captions(tmp_path / "voice.mp3", "Leonida is Florida.", srt_path, model=model)

    assert captions.srt_path == srt_path
    assert srt_path.read_text(encoding="utf-8").startswith("1\n00:00:00,000 --> 00:00:01,500\nLeonida is Florida.")
    assert len(captions.words) == 3
    assert captions.dropped_words == 1
    assert captions.audio_duration == pytest.approx(3.0)


def test_no_words_raises(tmp_path: Path) -> None:
    with pytest.raises(CaptionError, match="no words"):
        make_captions(tmp_path / "voice.mp3", "text", tmp_path / "c.srt", model=FakeWhisper([]))
