"""Tests for ffmpeg assembly. Command building is tested without ffmpeg; one test renders for real."""

import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from shortsforge.agents.models import Script
from shortsforge.media import assemble
from shortsforge.media.assemble import AssemblyError, CaptionImage, assemble_video, build_command, load_inputs
from shortsforge.media.generated import GeneratedBackground
from shortsforge.media.models import CaptionChunk, Captions, CaptionWord, Clip
from shortsforge.media.timeline import Segment
from shortsforge.media.tts import narration_text

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def clip(name: str) -> Clip:
    return Clip(keyword=name, path=Path(f"{name}.mp4"), source="pixabay", width=1920, height=1080, duration=5)


def test_command_crops_every_clip_and_overlays_each_caption(tmp_path: Path) -> None:
    segments = [Segment(clip=clip("a"), start=0, end=3), Segment(clip=clip("b"), start=3, end=7.5)]
    captions = [CaptionImage(path=Path("c1.png"), start=0.2, end=1.0), CaptionImage(path=Path("c2.png"), start=3.1, end=4)]

    cmd = build_command(segments, Path("voice.mp3"), captions, tmp_path / "short.mp4")

    graph = cmd[cmd.index("-filter_complex") + 1]
    assert graph.count("crop=1080:1920") == 2  # every clip filled to 9:16
    assert "concat=n=2" in graph
    assert "between(t,0.200,1.000)" in graph and "between(t,3.100,4.000)" in graph
    assert cmd.count("-stream_loop") == 2  # short clips loop instead of ending early
    assert cmd[cmd.index("-t", cmd.index("-filter_complex")) + 1] == "7.500"  # video = timeline length
    assert ["-map", "2:a"] == cmd[cmd.index("-map", cmd.index("-map") + 1) : cmd.index("-map", cmd.index("-map") + 1) + 2]
    assert cmd[-1] == str(tmp_path / "short.mp4")


def test_ffmpeg_failure_raises_clear_error(valid_script: Script, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(assemble.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def failing(cmd: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(cmd, 1, b"", b"Invalid data found when processing input")

    with pytest.raises(AssemblyError, match="Invalid data"):
        assemble_video(valid_script, timed_captions(valid_script, 0.3), clips_for(valid_script, tmp_path, None),
                       tmp_path / "voice.mp3", tmp_path / "short.mp4", run=failing)  # fmt: skip


def test_load_inputs_names_the_missing_file_and_command(tmp_path: Path) -> None:
    with pytest.raises(AssemblyError, match=r"(?s)Missing .*script.json.*script_loop"):
        load_inputs(tmp_path)


def timed_captions(script: Script, seconds_per_word: float) -> Captions:
    words = [
        CaptionWord(text=w, start=i * seconds_per_word, end=(i + 1) * seconds_per_word)
        for i, w in enumerate(narration_text(script).split())
    ]
    chunks = [CaptionChunk(text=" ".join(w.text for w in words[i : i + 3]), start=words[i].start,
                           end=words[min(i + 2, len(words) - 1)].end) for i in range(0, len(words), 3)]  # fmt: skip
    return Captions(words=words, chunks=chunks, audio_duration=words[-1].end)


def clips_for(script: Script, tmp_path: Path, source: GeneratedBackground | None) -> list[Clip]:
    if source is None:
        return [clip(line.visual_keyword) for line in script.lines]
    return [c for line in script.lines if (c := source.find_clip(line.visual_keyword, 0.5))]


@needs_ffmpeg
def test_renders_a_real_vertical_short(valid_script: Script, tmp_path: Path) -> None:
    captions = timed_captions(valid_script, seconds_per_word=0.05)  # ~2s video keeps the test fast
    voice = tmp_path / "voice.mp3"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"sine=f=440:d={captions.audio_duration}", str(voice)], check=True)  # fmt: skip
    clips = clips_for(valid_script, tmp_path, GeneratedBackground(tmp_path / "clips"))

    video = assemble_video(valid_script, captions, clips, voice, tmp_path / "short.mp4")

    assert (video.width, video.height) == (1080, 1920)
    assert video.duration == pytest.approx(captions.audio_duration + 0.6, abs=0.15)
    audio = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_name",
                            "-of", "json", str(video.path)], capture_output=True, text=True, check=True)  # fmt: skip
    assert json.loads(audio.stdout)["streams"][0]["codec_name"] == "aac"
    assert len(list((tmp_path / "caption_images").glob("*.png"))) == len(captions.chunks)
