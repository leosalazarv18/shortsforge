"""Assembly step: clips + voice-over + captions -> a 1080x1920 MP4 Short, with ffmpeg.

CLI (needs the files from the script, narrate and clips steps in one folder):
    python -m shortsforge.media.assemble --dir output/gta
"""

import argparse
import json
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from shortsforge.agents.models import Script
from shortsforge.media.caption_images import load_font, render_caption
from shortsforge.media.models import CaptionChunk, Captions, Clip
from shortsforge.media.timeline import Segment, TimelineError, build_timeline
from shortsforge.script_file import ScriptFileError, load_script

WIDTH, HEIGHT, FPS = 1080, 1920, 30
CAPTION_CENTER_Y = 1300  # lower-middle: clear of YouTube's title and buttons at the bottom
BACKGROUND_DIM = -0.06  # slightly darker background so white captions stand out

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[bytes]]


class AssemblyError(RuntimeError):
    """ffmpeg could not build the video, or the inputs don't fit together."""


class CaptionImage(BaseModel):
    path: Path
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class Video(BaseModel):
    """The finished Short."""

    path: Path
    width: int
    height: int
    duration: float


def _run(cmd: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, capture_output=True, check=False)


def render_caption_images(chunks: Sequence[CaptionChunk], out_dir: Path) -> list[CaptionImage]:
    font = load_font()
    images: list[CaptionImage] = []
    for number, chunk in enumerate(chunks, start=1):
        path = out_dir / f"caption_{number:03d}.png"
        render_caption(chunk.text, path, font)
        images.append(CaptionImage(path=path, start=chunk.start, end=chunk.end))
    return images


def build_command(
    segments: Sequence[Segment], voice_path: Path, captions: Sequence[CaptionImage], out_path: Path
) -> list[str]:
    """One ffmpeg call: fit each clip to 9:16, join them, overlay timed captions, add the voice."""
    total = segments[-1].end
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for segment in segments:  # loop each clip in case it is shorter than its segment
        cmd += ["-stream_loop", "-1", "-t", f"{segment.duration:.3f}", "-i", str(segment.clip.path)]
    voice_index = len(segments)
    cmd += ["-i", str(voice_path)]
    for caption in captions:  # a still image, shown only while its words are spoken
        cmd += ["-loop", "1", "-t", f"{caption.end + 0.1:.3f}", "-i", str(caption.path)]

    filters: list[str] = []
    for i, segment in enumerate(segments):
        filters.append(
            f"[{i}:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},"
            f"setsar=1,fps={FPS},trim=duration={segment.duration:.3f},setpts=PTS-STARTPTS[v{i}]"
        )
    joined = "".join(f"[v{i}]" for i in range(len(segments)))
    filters.append(f"{joined}concat=n={len(segments)}:v=1:a=0,eq=brightness={BACKGROUND_DIM}[bg]")
    previous = "bg"
    for n, caption in enumerate(captions):
        label = f"c{n}"
        filters.append(
            f"[{previous}][{voice_index + 1 + n}:v]overlay=x=(W-w)/2:y={CAPTION_CENTER_Y}-h/2:"
            f"enable='between(t,{caption.start:.3f},{caption.end:.3f})'[{label}]"
        )
        previous = label

    cmd += ["-filter_complex", ";".join(filters), "-map", f"[{previous}]", "-map", f"{voice_index}:a"]
    cmd += ["-t", f"{total:.3f}", "-r", str(FPS)]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_path)]
    return cmd


def probe_video(path: Path, run: Runner = _run) -> Video:
    """Read the real size and length of the rendered file with ffprobe."""
    result = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                  "stream=width,height:format=duration", "-of", "json", str(path)])  # fmt: skip
    if result.returncode != 0:
        raise AssemblyError(f"ffprobe could not read {path}: {result.stderr.decode(errors='replace')[-300:]}")
    info = json.loads(result.stdout)
    stream = info["streams"][0]
    return Video(path=path, width=stream["width"], height=stream["height"], duration=float(info["format"]["duration"]))


def assemble_video(
    script: Script,
    captions: Captions,
    clips: Sequence[Clip],
    voice_path: Path,
    out_path: Path,
    run: Runner = _run,
) -> Video:
    """Render the final Short and check it really is 1080x1920."""
    if shutil.which("ffmpeg") is None:
        raise AssemblyError("ffmpeg is not installed; install it with: brew install ffmpeg")
    try:
        segments = build_timeline(script, captions, clips)
    except TimelineError as exc:
        raise AssemblyError(str(exc)) from exc
    caption_images = render_caption_images(captions.chunks, out_path.parent / "caption_images")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = run(build_command(segments, voice_path, caption_images, out_path))
    if result.returncode != 0:
        raise AssemblyError(f"ffmpeg failed: {result.stderr.decode(errors='replace').strip()[-500:]}")
    video = probe_video(out_path, run)
    if (video.width, video.height) != (WIDTH, HEIGHT):
        raise AssemblyError(f"Rendered video is {video.width}x{video.height}, expected {WIDTH}x{HEIGHT}")
    return video


def load_inputs(folder: Path) -> tuple[Script, Captions, list[Clip], Path]:
    """Read everything the earlier steps saved in `folder`, explaining what is missing."""
    steps = {
        "script.json": f'python -m shortsforge.pipeline.script_loop "topic" --save {folder}/script.json',
        "voice.mp3": f"python -m shortsforge.media.narrate --script {folder}/script.json --out {folder}",
        "captions.json": f"python -m shortsforge.media.narrate --script {folder}/script.json --out {folder}",
        "clips.json": f"python -m shortsforge.media.clips --script {folder}/script.json --out {folder}",
    }
    for name, command in steps.items():
        if not (folder / name).is_file():
            raise AssemblyError(f"Missing {folder / name}. Create it with:\n  {command}")
    try:
        script = load_script(folder / "script.json")
    except ScriptFileError as exc:
        raise AssemblyError(str(exc)) from exc
    captions = Captions.model_validate_json((folder / "captions.json").read_text(encoding="utf-8"))
    clip_data = json.loads((folder / "clips.json").read_text(encoding="utf-8"))
    clips = [Clip.model_validate(c) for c in clip_data["clips"]]
    return script, captions, clips, folder / "voice.mp3"


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble the final 1080x1920 Short with ffmpeg.")
    parser.add_argument("--dir", type=Path, required=True, help="Folder with script.json, voice.mp3, captions.json, clips.json")
    parser.add_argument("--out", type=Path, help="Output MP4 (default: <dir>/short.mp4)")
    args = parser.parse_args()

    try:
        script, captions, clips, voice = load_inputs(args.dir)
        video = assemble_video(script, captions, clips, voice, args.out or args.dir / "short.mp4")
    except AssemblyError as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")
    print(f"Video: {video.path} ({video.width}x{video.height}, {video.duration:.1f}s)")


if __name__ == "__main__":
    main()
