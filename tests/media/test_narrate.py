"""Tests for the narration step and CLI. TTS and Whisper are replaced by fakes."""

from pathlib import Path

import pytest

from shortsforge.agents.models import Script
from shortsforge.media import narrate as narrate_module
from shortsforge.media.models import CaptionChunk, Captions, CaptionWord, VoiceOver
from shortsforge.media.tts import narration_text


@pytest.fixture
def fake_media(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Replace the two media steps and record what they were asked to do."""
    seen: dict[str, object] = {"duration": 38.0}

    def fake_voice(text: str, out_path: Path) -> VoiceOver:
        seen["text"], seen["audio"] = text, out_path
        return VoiceOver(audio_path=out_path, voice="en-US-GuyNeural", text=text)

    def fake_captions(audio_path: Path, narration: str, srt_path: Path) -> Captions:
        seen["prompt"], seen["srt"] = narration, srt_path
        word = CaptionWord(text="Hi", start=0, end=0.5)
        return Captions(
            words=[word],
            chunks=[CaptionChunk(text="Hi", start=0, end=0.5)],
            audio_duration=float(seen["duration"]),  # type: ignore[arg-type]
            srt_path=srt_path,
        )

    monkeypatch.setattr(narrate_module, "synthesize_voice", fake_voice)
    monkeypatch.setattr(narrate_module, "make_captions", fake_captions)
    monkeypatch.setattr(narrate_module, "load_dotenv", lambda: None)
    return seen


def test_narrate_writes_both_files_in_out_dir(fake_media: dict[str, object], tmp_path: Path) -> None:
    result = narrate_module.narrate("Hi there.", tmp_path)

    assert fake_media["audio"] == tmp_path / "voice.mp3"
    assert fake_media["srt"] == tmp_path / "captions.srt"
    assert fake_media["prompt"] == "Hi there."  # captions are aligned to the narration text
    assert result.in_target_length is True
    saved = Captions.model_validate_json((tmp_path / "captions.json").read_text(encoding="utf-8"))
    assert saved == result.captions  # word timings saved for the assembly step


def test_cli_reads_script_file_and_warns_when_too_short(
    fake_media: dict[str, object],
    valid_script: Script,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script_file = tmp_path / "script.json"
    script_file.write_text(valid_script.model_dump_json(), encoding="utf-8")
    fake_media["duration"] = 12.0
    monkeypatch.setattr("sys.argv", ["narrate", "--script", str(script_file), "--out", str(tmp_path / "out")])

    narrate_module.main()

    assert fake_media["text"] == narration_text(valid_script)
    out = capsys.readouterr().out
    assert "Duration: 12.0s" in out
    assert "Warning: a Short should be 30-45s" in out


def test_cli_with_plain_text_does_not_warn(
    fake_media: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_media["duration"] = 2.0
    monkeypatch.setattr("sys.argv", ["narrate", "Quick test", "--out", str(tmp_path)])

    narrate_module.main()

    assert fake_media["text"] == "Quick test"
    assert "Warning" not in capsys.readouterr().out


def test_cli_with_missing_script_exits_with_clear_message(
    fake_media: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["narrate", "--script", str(tmp_path / "nope.json")])

    with pytest.raises(SystemExit) as exc_info:
        narrate_module.main()

    assert exc_info.value.code == 1
    assert "Script file not found" in capsys.readouterr().err
    assert "text" not in fake_media  # nothing was synthesized
