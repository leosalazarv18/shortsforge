"""Captions step: word timings from faster-whisper, grouped into short subtitles (SRT).

Whisper is used only for *timing*. The caption *text* always comes from the script:
Whisper's words are aligned to the script's words, so misheard names take the script's
spelling and words Whisper invents (it can "hallucinate" on trailing silence) are dropped.
"""

import difflib
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

from shortsforge.media.models import CaptionChunk, Captions, CaptionWord

DEFAULT_WHISPER_MODEL = "base.en"  # small, English-only, fast on CPU
MAX_WORDS_PER_CHUNK = 3  # Shorts captions read best in 1-3 word bursts
SENTENCE_END = (".", "!", "?")


class CaptionError(RuntimeError):
    """Raised when no usable captions could be produced."""


class Transcriber(Protocol):
    """The part of faster_whisper.WhisperModel we use; lets tests pass a fake."""

    def transcribe(self, audio: str, **kwargs: Any) -> tuple[Iterable[Any], Any]: ...


def get_whisper_model_name() -> str:
    return os.environ.get("WHISPER_MODEL") or DEFAULT_WHISPER_MODEL


def load_model(name: str) -> Transcriber:
    """Load faster-whisper on CPU. The first call downloads the model (base.en is ~150 MB)."""
    from faster_whisper import WhisperModel  # imported here: slow import, not needed in tests

    return WhisperModel(name, device="cpu", compute_type="int8")


def transcribe_words(audio_path: Path, model: Transcriber | None = None) -> tuple[list[CaptionWord], float]:
    """Return every word Whisper heard with its timing, and the audio duration in seconds."""
    model = model or load_model(get_whisper_model_name())
    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        word_timestamps=True,
        vad_filter=True,  # skip silence, where Whisper tends to invent words
        condition_on_previous_text=False,  # stops one invented phrase from repeating
    )
    words: list[CaptionWord] = []
    for segment in segments:  # a generator: transcription runs while we iterate
        for word in segment.words or []:
            text = word.word.strip()
            if text:
                words.append(CaptionWord(text=text, start=word.start, end=max(word.end, word.start)))
    return words, float(info.duration)


def _normalize(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def _spread(timings: list[tuple[float, float] | None], first: int, last: int, start: float, end: float) -> None:
    """Share the span [start, end] evenly between script words first..last-1."""
    count = last - first
    step = max(end - start, 0.0) / count
    for k in range(count):
        timings[first + k] = (start + k * step, start + (k + 1) * step)


def align_to_script(heard: list[CaptionWord], narration: str, duration: float) -> tuple[list[CaptionWord], int]:
    """Give every script word a timing taken from the words Whisper heard.

    Returns the timed script words and how many heard words matched nothing in the
    script (invented or extra words, which are dropped).
    """
    script_words = narration.split()
    matcher = difflib.SequenceMatcher(
        a=[_normalize(w.text) for w in heard], b=[_normalize(w) for w in script_words], autojunk=False
    )
    timings: list[tuple[float, float] | None] = [None] * len(script_words)
    dropped = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for k in range(j2 - j1):  # same words, or misheard one for one: reuse each timing
                timings[j1 + k] = (heard[i1 + k].start, heard[i1 + k].end)
        elif tag == "replace":  # different word counts: share the heard span
            _spread(timings, j1, j2, heard[i1].start, heard[i2 - 1].end)
        elif tag == "delete":  # heard but not in the script
            dropped += i2 - i1
        # "insert" (in the script but not heard) is filled from its neighbours below

    j = 0
    while j < len(timings):
        if timings[j] is not None:
            j += 1
            continue
        gap_end = j
        while gap_end < len(timings) and timings[gap_end] is None:
            gap_end += 1
        before = timings[j - 1][1] if j > 0 and timings[j - 1] else 0.0  # type: ignore[index]
        after_timing = timings[gap_end] if gap_end < len(timings) else None
        after = after_timing[0] if after_timing else max(duration, before)
        _spread(timings, j, gap_end, before, max(after, before))
        j = gap_end

    aligned: list[CaptionWord] = []
    previous_end = 0.0
    for text, timing in zip(script_words, timings, strict=True):
        assert timing is not None
        start = max(timing[0], previous_end)  # keep captions in order, never overlapping
        end = max(timing[1], start)
        aligned.append(CaptionWord(text=text, start=start, end=end))
        previous_end = end
    return aligned, dropped


def group_words(words: list[CaptionWord], max_words: int = MAX_WORDS_PER_CHUNK) -> list[CaptionChunk]:
    """Group words into subtitles of up to `max_words`, never running across a sentence end."""
    chunks: list[CaptionChunk] = []
    current: list[CaptionWord] = []
    for word in words:
        current.append(word)
        if len(current) == max_words or word.text.endswith(SENTENCE_END):
            chunks.append(_to_chunk(current))
            current = []
    if current:
        chunks.append(_to_chunk(current))
    return chunks


def _to_chunk(words: list[CaptionWord]) -> CaptionChunk:
    return CaptionChunk(text=" ".join(w.text for w in words), start=words[0].start, end=words[-1].end)


def format_srt_time(seconds: float) -> str:
    """Format seconds as an SRT timestamp: HH:MM:SS,mmm."""
    total_ms = round(seconds * 1000)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def to_srt(chunks: list[CaptionChunk]) -> str:
    """Render subtitle chunks as an SRT file, which ffmpeg can burn into the video."""
    blocks = [
        f"{i}\n{format_srt_time(c.start)} --> {format_srt_time(c.end)}\n{c.text}\n"
        for i, c in enumerate(chunks, start=1)
    ]
    return "\n".join(blocks)


def make_captions(
    audio_path: Path, narration: str, srt_path: Path, model: Transcriber | None = None
) -> Captions:
    """Time the narration with Whisper, group it into subtitles and write an SRT file."""
    heard, duration = transcribe_words(audio_path, model=model)
    if not heard:
        raise CaptionError(f"Whisper found no words in {audio_path}")
    words, dropped = align_to_script(heard, narration, duration)
    chunks = group_words(words)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text(to_srt(chunks), encoding="utf-8")
    return Captions(words=words, chunks=chunks, audio_duration=duration, srt_path=srt_path, dropped_words=dropped)
