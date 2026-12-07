"""Pydantic models for the media steps (voice-over and captions)."""

from pathlib import Path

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
