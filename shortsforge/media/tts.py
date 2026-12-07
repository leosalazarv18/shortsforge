"""Voice-over step: turns a script into narration audio with edge-tts (free, no API key)."""

import os
from pathlib import Path

import edge_tts

from shortsforge.agents.models import Script
from shortsforge.media.models import VoiceOver

DEFAULT_VOICE = "en-US-GuyNeural"
DEFAULT_RATE = "+10%"  # slightly faster than normal suits Shorts pacing


class VoiceOverError(RuntimeError):
    """Raised when edge-tts fails to produce an audio file."""


def get_voice() -> str:
    return os.environ.get("TTS_VOICE") or DEFAULT_VOICE


def get_rate() -> str:
    return os.environ.get("TTS_RATE") or DEFAULT_RATE


def narration_text(script: Script) -> str:
    """The words to speak: the hook followed by every line, in order."""
    return " ".join([script.hook, *(line.text for line in script.lines)])


def synthesize_voice(text: str, out_path: Path) -> VoiceOver:
    """Speak `text` with edge-tts and save it as an MP3 at `out_path`."""
    voice = get_voice()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        edge_tts.Communicate(text, voice, rate=get_rate()).save_sync(str(out_path))
    except Exception as exc:  # edge-tts raises several network/service error types
        raise VoiceOverError(f"edge-tts failed with voice {voice!r}: {exc}") from exc

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise VoiceOverError(f"edge-tts produced no audio at {out_path}")
    return VoiceOver(audio_path=out_path, voice=voice, text=text)
