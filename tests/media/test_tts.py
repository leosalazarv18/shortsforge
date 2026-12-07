"""Tests for the voice-over step. edge-tts is mocked: no network calls."""

from pathlib import Path

import pytest

from shortsforge.agents.models import Script
from shortsforge.media import tts
from shortsforge.media.tts import DEFAULT_RATE, DEFAULT_VOICE, VoiceOverError, narration_text, synthesize_voice


class FakeCommunicate:
    """Stands in for edge_tts.Communicate and records how it was called."""

    calls: list[dict[str, str]] = []
    audio: bytes = b"ID3fake-mp3-bytes"

    def __init__(self, text: str, voice: str, *, rate: str) -> None:
        FakeCommunicate.calls.append({"text": text, "voice": voice, "rate": rate})

    def save_sync(self, path: str) -> None:
        Path(path).write_bytes(self.audio)


@pytest.fixture(autouse=True)
def fake_edge_tts(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeCommunicate.calls = []
    FakeCommunicate.audio = b"ID3fake-mp3-bytes"
    monkeypatch.setattr(tts.edge_tts, "Communicate", FakeCommunicate)
    monkeypatch.delenv("TTS_VOICE", raising=False)
    monkeypatch.delenv("TTS_RATE", raising=False)


def test_narration_is_hook_then_lines(valid_script: Script) -> None:
    text = narration_text(valid_script)
    assert text.startswith(valid_script.hook)
    assert text.endswith(valid_script.lines[-1].text)
    assert all(line.text in text for line in valid_script.lines)


def test_synthesize_saves_audio_with_defaults(tmp_path: Path) -> None:
    out = tmp_path / "run" / "voice.mp3"  # parent folder does not exist yet

    voice_over = synthesize_voice("Hello gamers.", out)

    assert out.read_bytes() == FakeCommunicate.audio
    assert voice_over.voice == DEFAULT_VOICE
    assert FakeCommunicate.calls == [{"text": "Hello gamers.", "voice": DEFAULT_VOICE, "rate": DEFAULT_RATE}]


def test_voice_and_rate_come_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TTS_VOICE", "en-GB-RyanNeural")
    monkeypatch.setenv("TTS_RATE", "+0%")

    synthesize_voice("Hi.", tmp_path / "voice.mp3")

    assert FakeCommunicate.calls[0]["voice"] == "en-GB-RyanNeural"
    assert FakeCommunicate.calls[0]["rate"] == "+0%"


def test_edge_tts_failure_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_save(self: FakeCommunicate, path: str) -> None:
        raise ConnectionError("service unavailable")

    monkeypatch.setattr(FakeCommunicate, "save_sync", broken_save)

    with pytest.raises(VoiceOverError, match="service unavailable"):
        synthesize_voice("Hi.", tmp_path / "voice.mp3")


def test_empty_audio_raises(tmp_path: Path) -> None:
    FakeCommunicate.audio = b""
    with pytest.raises(VoiceOverError, match="no audio"):
        synthesize_voice("Hi.", tmp_path / "voice.mp3")
