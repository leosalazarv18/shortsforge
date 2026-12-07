"""Pydantic models for the media steps (voice-over and captions)."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class VoiceOver(BaseModel):
    """A synthesized narration audio file."""

    audio_path: Path
    voice: str = Field(description="edge-tts voice name, e.g. en-US-GuyNeural.")
    text: str = Field(description="The exact text that was spoken.")


class TimedText(BaseModel):
    """Text with a start and end time in seconds."""

    text: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)

    @model_validator(mode="after")
    def end_after_start(self) -> "TimedText":
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) is before start ({self.start})")
        return self


class CaptionWord(TimedText):
    """One transcribed word with its timing."""


class CaptionChunk(TimedText):
    """A short group of words shown on screen together (one subtitle)."""


class Captions(BaseModel):
    """Word timings and the subtitle chunks built from them."""

    words: list[CaptionWord]
    chunks: list[CaptionChunk]
    audio_duration: float = Field(ge=0, description="Length of the narration in seconds.")
    srt_path: Path | None = None
    dropped_words: int = Field(default=0, ge=0, description="Words Whisper heard that are not in the script.")


class Clip(BaseModel):
    """A background video clip for one script line."""

    keyword: str = Field(description="The visual_keyword it was found for.")
    path: Path
    source: Literal["pixabay", "generated"]
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    duration: float = Field(gt=0, description="Clip length in seconds.")
    page_url: str | None = Field(default=None, description="Where the clip came from, for credits.")
    author: str | None = None

    @property
    def is_portrait(self) -> bool:
        return self.height > self.width
