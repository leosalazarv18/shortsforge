"""One command from topic to MP4: script -> voice and captions -> clips -> video.

CLI:
    python -m shortsforge.pipeline.run "3 GTA VI details you missed"
    python -m shortsforge.pipeline.run "..." --allow-unapproved
"""

import argparse
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from shortsforge.agents.llm import MISSING_KEY_MESSAGE, has_api_key
from shortsforge.agents.models import Script
from shortsforge.media.assemble import AssemblyError, Video, assemble_video
from shortsforge.media.clip_source import ClipSourceError
from shortsforge.media.clips import ClipSelection, credits_text, default_sources, fetch_clips
from shortsforge.media.generated import slugify
from shortsforge.media.models import Captions, Clip
from shortsforge.media.narrate import TARGET_SECONDS, Narration, narrate
from shortsforge.media.tts import narration_text
from shortsforge.pipeline.models import ReviewedScript
from shortsforge.pipeline.script_loop import generate_reviewed_script
from shortsforge.script_file import save_script

DEFAULT_RUNS_DIR = Path("output/runs")

GenerateFn = Callable[[str], ReviewedScript]
NarrateFn = Callable[[str, Path], Narration]
ClipsFn = Callable[[Script, Path], ClipSelection]
AssembleFn = Callable[[Script, Captions, list[Clip], Path, Path], Video]


class PipelineError(RuntimeError):
    """A media step failed after the script was written."""


class RunResult(BaseModel):
    """Everything one pipeline run produced. `video` is None when the script was rejected."""

    topic: str
    run_dir: Path
    status: Literal["completed", "rejected"]
    reviewed: ReviewedScript
    narration: Narration | None = None
    clips: ClipSelection | None = None
    video: Video | None = None


def find_default_clips(script: Script, run_dir: Path) -> ClipSelection:
    sources, setup_notes = default_sources(run_dir)
    selection = fetch_clips(script, sources)
    return selection.model_copy(update={"notes": [*setup_notes, *selection.notes]})


def make_run_dir(topic: str, runs_dir: Path, now: datetime) -> Path:
    """A new folder per run, e.g. output/runs/20261207-153000-gta-vi-details. Never reuses one."""
    base = runs_dir / f"{now:%Y%m%d-%H%M%S}-{slugify(topic)[:40].strip('-')}"
    run_dir, n = base, 1
    while run_dir.exists():
        n += 1
        run_dir = base.with_name(f"{base.name}-{n}")
    run_dir.mkdir(parents=True)
    return run_dir


def run_pipeline(
    topic: str,
    *,
    allow_unapproved: bool = False,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    now: Callable[[], datetime] = datetime.now,
    generate: GenerateFn = generate_reviewed_script,
    narrate_fn: NarrateFn = narrate,
    clips_fn: ClipsFn = find_default_clips,
    assemble_fn: AssembleFn = assemble_video,
) -> RunResult:
    """Run every step in order, saving each step's output in the run folder.

    The review gate comes first: an unapproved script stops the run before any audio or
    video work, unless allow_unapproved is set. Each step is injectable for testing.
    """
    run_dir = make_run_dir(topic, runs_dir, now())
    reviewed = generate(topic)
    save_script(reviewed.script, run_dir / "script.json")
    (run_dir / "review.json").write_text(reviewed.model_dump_json(indent=2), encoding="utf-8")
    if not reviewed.approved and not allow_unapproved:
        return RunResult(topic=topic, run_dir=run_dir, status="rejected", reviewed=reviewed)

    script = reviewed.script
    narration = narrate_fn(narration_text(script), run_dir)
    try:
        clips = clips_fn(script, run_dir)
    except ClipSourceError as exc:
        raise PipelineError(f"Clip step failed: {exc}") from exc
    (run_dir / "clips.json").write_text(clips.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "credits.txt").write_text(credits_text(clips.clips), encoding="utf-8")
    try:
        video = assemble_fn(script, narration.captions, clips.clips, narration.voice_over.audio_path, run_dir / "short.mp4")
    except AssemblyError as exc:
        raise PipelineError(f"Assembly step failed: {exc}") from exc
    return RunResult(
        topic=topic, run_dir=run_dir, status="completed", reviewed=reviewed, narration=narration, clips=clips, video=video
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a YouTube Short from a topic in one command.")
    parser.add_argument("topic", help='e.g. "3 GTA VI details you missed"')
    parser.add_argument(
        "--allow-unapproved", action="store_true", help="Make the video even if the reviewer scores the script below the pass mark"
    )
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR, help=f"Where run folders go (default {DEFAULT_RUNS_DIR})")
    args = parser.parse_args()

    load_dotenv()
    if not has_api_key():
        parser.exit(status=1, message=MISSING_KEY_MESSAGE)

    print(f"Writing and reviewing a script for: {args.topic}")
    try:
        result = run_pipeline(args.topic, allow_unapproved=args.allow_unapproved, runs_dir=args.runs_dir)
    except PipelineError as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")

    reviewed = result.reviewed
    print(f"Run folder: {result.run_dir}")
    print(f"Script:     \"{reviewed.script.title}\" scored {reviewed.review.score}/10 after {reviewed.rewrites} rewrite(s)")
    print(f"LLM cost:   ${reviewed.total_cost_usd:.6f} ({reviewed.total_tokens} tokens)")
    if result.status == "rejected":
        parser.exit(
            status=2,
            message=(
                f"\nStopped: the script was not approved. Reviewer feedback:\n  {reviewed.review.feedback}\n"
                f"Try a different topic, or rerun with --allow-unapproved to make the video anyway.\n"
            ),
        )
    assert result.narration and result.clips and result.video
    duration = result.narration.captions.audio_duration
    print(f"Voice:      {duration:.1f}s ({result.narration.voice_over.voice})")
    if not result.narration.in_target_length:
        low, high = TARGET_SECONDS
        print(f"Warning:    a Short should be {low:.0f}-{high:.0f}s")
    for note in result.clips.notes:
        print(f"Clip note:  {note}")
    print(f"Video:      {result.video.path} ({result.video.width}x{result.video.height}, {result.video.duration:.1f}s)")
    if not reviewed.approved:
        print("Note:       made with --allow-unapproved; the script did not pass review")


if __name__ == "__main__":
    main()
