"""Captions step: word timings from faster-whisper, grouped into short subtitles (SRT)."""

import os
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


def transcribe_words(
    audio_path: Path, prompt: str | None = None, model: Transcriber | None = None
) -> tuple[list[CaptionWord], float]:
    """Return every spoken word with its timing, and the audio duration in seconds.

    `prompt` is the narration text: Whisper uses it as a hint, so names like
    "Leonida" are spelled the way the script spells them.
    """
    model = model or load_model(get_whisper_model_name())
    segments, info = model.transcribe(
        str(audio_path), language="en", word_timestamps=True, initial_prompt=prompt
    )
    words: list[CaptionWord] = []
    for segment in segments:  # a generator: transcription runs while we iterate
        for word in segment.words or []:
            text = word.word.strip()
            if text:
                words.append(CaptionWord(text=text, start=word.start, end=max(word.end, word.start)))
    return words, float(info.duration)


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
    """Transcribe the narration audio, group it into subtitles and write an SRT file."""
    words, duration = transcribe_words(audio_path, prompt=narration, model=model)
    if not words:
        raise CaptionError(f"Whisper found no words in {audio_path}")
    chunks = group_words(words)
    srt_path.parent.mkdir(parents=True, exist_ok=True)
    srt_path.write_text(to_srt(chunks), encoding="utf-8")
    return Captions(words=words, chunks=chunks, audio_duration=duration, srt_path=srt_path)
