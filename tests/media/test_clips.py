"""Tests for picking one clip per line across sources. Sources are fakes: no network, no ffmpeg."""

from pathlib import Path

import pytest

from shortsforge.agents.models import Script
from shortsforge.media.clip_source import ClipSourceError
from shortsforge.media.clips import credits_text, default_sources, fetch_clips
from shortsforge.media.generated import GeneratedBackground
from shortsforge.media.models import Clip
from shortsforge.media.pixabay import PixabayClipSource


def make_clip(keyword: str, source: str = "pixabay", author: str | None = "ana") -> Clip:
    return Clip(
        keyword=keyword,
        path=Path(f"{source}-{keyword}.mp4"),
        source=source,  # type: ignore[arg-type]
        width=1920,
        height=1080,
        duration=10,
        page_url=f"https://pixabay.com/videos/{keyword}/" if source == "pixabay" else None,
        author=author if source == "pixabay" else None,
    )


class FakeSource:
    def __init__(self, name: str, behaviour: str) -> None:
        self.name = name
        self.behaviour = behaviour  # "ok", "none" or "fail"
        self.calls: list[tuple[str, float]] = []

    def find_clip(self, keyword: str, min_duration: float) -> Clip | None:
        self.calls.append((keyword, min_duration))
        if self.behaviour == "fail":
            raise ClipSourceError("service down")
        if self.behaviour == "none":
            return None
        return make_clip(keyword, "generated" if self.name == "generated" else "pixabay")


def test_one_clip_per_line_from_first_source(valid_script: Script) -> None:
    primary = FakeSource("pixabay", "ok")
    fallback = FakeSource("generated", "ok")

    selection = fetch_clips(valid_script, [primary, fallback], min_duration=7)

    assert [c.keyword for c in selection.clips] == [line.visual_keyword for line in valid_script.lines]
    assert all(c.source == "pixabay" for c in selection.clips)
    assert fallback.calls == []  # never needed
    assert primary.calls[0][1] == 7
    assert selection.notes == []


@pytest.mark.parametrize("behaviour", ["none", "fail"])
def test_falls_back_and_explains_why(valid_script: Script, behaviour: str) -> None:
    selection = fetch_clips(valid_script, [FakeSource("pixabay", behaviour), FakeSource("generated", "ok")])

    assert all(c.source == "generated" for c in selection.clips)
    assert len(selection.notes) == len(valid_script.lines)
    assert "pixabay" in selection.notes[0]


def test_raises_when_every_source_fails(valid_script: Script) -> None:
    with pytest.raises(ClipSourceError, match="line 1"):
        fetch_clips(valid_script, [FakeSource("pixabay", "fail"), FakeSource("generated", "fail")])


def test_default_sources_without_key_uses_generated_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PIXABAY_API_KEY", raising=False)
    sources, notes = default_sources(tmp_path)
    assert [type(s) for s in sources] == [GeneratedBackground]
    assert "PIXABAY_API_KEY is not set" in notes[0]


def test_default_sources_with_key_puts_pixabay_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PIXABAY_API_KEY", "test-key")
    sources, notes = default_sources(tmp_path, cache_dir=tmp_path / "cache")
    assert [type(s) for s in sources] == [PixabayClipSource, GeneratedBackground]
    assert notes == []


def test_credits_list_pixabay_clips_once() -> None:
    clips = [make_clip("city"), make_clip("city"), make_clip("lava", source="generated")]
    assert credits_text(clips) == "Video by ana on Pixabay: https://pixabay.com/videos/city/\n"
    assert credits_text([make_clip("lava", source="generated")]) == ""


def test_cli_with_missing_script_exits_with_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from shortsforge.media import clips

    missing = tmp_path / "script.json"
    monkeypatch.setattr("sys.argv", ["clips", "--script", str(missing), "--out", str(tmp_path)])

    with pytest.raises(SystemExit) as exc_info:
        clips.main()

    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "Script file not found" in err
    assert "Traceback" not in err
