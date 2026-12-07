"""Tests for the generated-background fallback."""

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from shortsforge.media.clip_source import ClipSourceError
from shortsforge.media.generated import PALETTES, GeneratedBackground, build_command, palette_for, slugify

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def test_palette_is_stable_per_keyword() -> None:
    assert palette_for("Lava Cave") == palette_for("lava cave")
    assert palette_for("lava cave") in PALETTES


def test_slugify() -> None:
    assert slugify("Neon Beach!") == "neon-beach"
    assert slugify("???") == "clip"


def test_command_is_vertical_and_exact_length(tmp_path: Path) -> None:
    cmd = build_command("city", 6.5, tmp_path / "out.mp4")
    assert "gradients=s=1080x1920" in cmd[cmd.index("-i") + 1]
    assert cmd[cmd.index("-t") + 1] == "6.5"
    assert cmd[-1] == str(tmp_path / "out.mp4")


def test_ffmpeg_failure_raises_clear_error(tmp_path: Path) -> None:
    def failing(cmd: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 1, b"", b"Unknown filter 'gradients'")

    with pytest.raises(ClipSourceError, match="Unknown filter"):
        GeneratedBackground(tmp_path, run=failing).find_clip("city", 5)


@needs_ffmpeg
def test_generates_real_vertical_clip(tmp_path: Path) -> None:
    clip = GeneratedBackground(tmp_path).find_clip("neon beach", min_duration=1.5)

    assert clip.path.exists() and clip.is_portrait
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height:format=duration",
         "-of", "default=nw=1", str(clip.path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert "width=1080" in probe.stdout and "height=1920" in probe.stdout
    assert "duration=1.5" in probe.stdout
