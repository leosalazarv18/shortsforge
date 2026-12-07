"""Tests for the one-command pipeline. Every step is faked: no API calls, no audio, no ffmpeg."""

from datetime import datetime
from pathlib import Path

import pytest

from shortsforge.agents.models import LLMUsage, ReviewResult, Script
from shortsforge.media.assemble import AssemblyError, Video
from shortsforge.media.clip_source import ClipSourceError
from shortsforge.media.clips import ClipSelection
from shortsforge.media.models import CaptionChunk, Captions, CaptionWord, Clip, VoiceOver
from shortsforge.media.narrate import Narration
from shortsforge.pipeline.models import ReviewedScript
from shortsforge.pipeline.run import PipelineError, RunResult, make_run_dir, run_pipeline
from shortsforge.script_file import load_script

NOW = datetime(2026, 12, 7, 15, 30, 0)


class FakeSteps:
    """Records which steps ran, in order."""

    def __init__(self, script: Script, score: int) -> None:
        self.script = script
        self.score = score
        self.calls: list[str] = []
        self.narrated_text: str | None = None

    def generate(self, topic: str) -> ReviewedScript:
        self.calls.append("generate")
        usage = LLMUsage(model="claude-haiku-5-5", input_tokens=10, output_tokens=5, cost_usd=0.001)
        review = ReviewResult(feedback="ok", score=self.score)
        return ReviewedScript(script=self.script, review=review, approved=self.score >= 7, rewrites=0, usages=[usage])

    def narrate(self, text: str, out_dir: Path) -> Narration:
        self.calls.append("narrate")
        self.narrated_text = text
        word = CaptionWord(text="Hi", start=0.0, end=0.5)
        captions = Captions(words=[word], chunks=[CaptionChunk(text="Hi", start=0.0, end=0.5)], audio_duration=35.0)
        voice = VoiceOver(audio_path=out_dir / "voice.mp3", voice="en-US-BrianNeural", text=text)
        return Narration(voice_over=voice, captions=captions)

    def clips(self, script: Script, run_dir: Path) -> ClipSelection:
        self.calls.append("clips")
        clip = Clip(keyword="k", path=run_dir / "c.mp4", source="pixabay", width=1080, height=1920, duration=8,
                    page_url="https://pixabay.com/videos/x", author="Ann")  # fmt: skip
        return ClipSelection(clips=[clip] * len(script.lines), notes=[])

    def assemble(self, script: Script, captions: Captions, clips: list[Clip], voice: Path, out: Path) -> Video:
        self.calls.append("assemble")
        return Video(path=out, width=1080, height=1920, duration=35.6)


def run(steps: FakeSteps, tmp_path: Path, allow_unapproved: bool = False) -> RunResult:
    return run_pipeline(
        "3 GTA VI details",
        allow_unapproved=allow_unapproved,
        runs_dir=tmp_path,
        now=lambda: NOW,
        generate=steps.generate,
        narrate_fn=steps.narrate,
        clips_fn=steps.clips,
        assemble_fn=steps.assemble,
    )


def test_approved_script_runs_every_step_in_order(valid_script: Script, tmp_path: Path) -> None:
    steps = FakeSteps(valid_script, score=8)

    result = run(steps, tmp_path)

    assert steps.calls == ["generate", "narrate", "clips", "assemble"]
    assert result.status == "completed"
    assert result.video is not None and result.video.path == result.run_dir / "short.mp4"
    assert steps.narrated_text is not None and steps.narrated_text.startswith(valid_script.hook)
    for name in ["script.json", "review.json", "clips.json", "credits.txt"]:
        assert (result.run_dir / name).is_file()
    assert load_script(result.run_dir / "script.json") == valid_script
    assert "Ann" in (result.run_dir / "credits.txt").read_text()


def test_unapproved_script_stops_before_any_media_work(valid_script: Script, tmp_path: Path) -> None:
    steps = FakeSteps(valid_script, score=5)

    result = run(steps, tmp_path)

    assert steps.calls == ["generate"]  # no voice, clips or video: saves time and API quota
    assert result.status == "rejected"
    assert result.video is None
    assert (result.run_dir / "script.json").is_file()  # kept so you can read what was rejected
    assert ReviewedScript.model_validate_json((result.run_dir / "review.json").read_text()).review.score == 5


def test_allow_unapproved_makes_the_video_anyway(valid_script: Script, tmp_path: Path) -> None:
    steps = FakeSteps(valid_script, score=5)

    result = run(steps, tmp_path, allow_unapproved=True)

    assert steps.calls == ["generate", "narrate", "clips", "assemble"]
    assert result.status == "completed"
    assert result.reviewed.approved is False


def test_each_run_gets_its_own_folder(tmp_path: Path) -> None:
    first = make_run_dir("GTA VI: 3 details!", tmp_path, NOW)
    second = make_run_dir("GTA VI: 3 details!", tmp_path, NOW)

    assert first.name == "20261207-153000-gta-vi-3-details"
    assert second.name == "20261207-153000-gta-vi-3-details-2"
    assert first.is_dir() and second.is_dir()


def test_clip_failure_becomes_pipeline_error(valid_script: Script, tmp_path: Path) -> None:
    steps = FakeSteps(valid_script, score=8)

    def failing_clips(script: Script, run_dir: Path) -> ClipSelection:
        raise ClipSourceError("no clip for line 1")

    steps.clips = failing_clips  # type: ignore[method-assign]
    with pytest.raises(PipelineError, match="Clip step failed: no clip for line 1"):
        run(steps, tmp_path)


def test_assembly_failure_becomes_pipeline_error(valid_script: Script, tmp_path: Path) -> None:
    steps = FakeSteps(valid_script, score=8)

    def failing_assemble(*args: object) -> Video:
        raise AssemblyError("ffmpeg failed")

    steps.assemble = failing_assemble  # type: ignore[method-assign]
    with pytest.raises(PipelineError, match="Assembly step failed: ffmpeg failed"):
        run(steps, tmp_path)
