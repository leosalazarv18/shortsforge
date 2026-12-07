"""Clip step: one background clip per script line, trying clip sources in order.

CLI:
    python -m shortsforge.media.clips --script output/gta/script.json --out output/gta
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

from shortsforge.agents.models import Script
from shortsforge.media.clip_source import ClipSource, ClipSourceError
from shortsforge.media.generated import GeneratedBackground
from shortsforge.media.models import Clip
from shortsforge.media.pixabay import PixabayClipSource
from shortsforge.script_file import ScriptFileError, load_script

DEFAULT_MIN_SECONDS = 6.0  # roughly how long one line stays on screen
DEFAULT_CACHE_DIR = Path("output/cache")


class ClipSelection(BaseModel):
    """The clip chosen for each script line, plus notes on any fallback used."""

    clips: list[Clip]
    notes: list[str]


def default_sources(out_dir: Path, cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[list[ClipSource], list[str]]:
    """Pixabay first (if a key is set), then the generated background, which always works."""
    sources: list[ClipSource] = []
    notes: list[str] = []
    api_key = os.environ.get("PIXABAY_API_KEY")
    if api_key:
        sources.append(PixabayClipSource(api_key, cache_dir))
    else:
        notes.append("PIXABAY_API_KEY is not set: using generated backgrounds only")
    sources.append(GeneratedBackground(out_dir / "clips"))
    return sources, notes


def fetch_clips(script: Script, sources: Sequence[ClipSource], min_duration: float = DEFAULT_MIN_SECONDS) -> ClipSelection:
    """Find a clip for every line's visual_keyword. A failing source never stops the run."""
    clips: list[Clip] = []
    notes: list[str] = []
    for number, line in enumerate(script.lines, start=1):
        keyword = line.visual_keyword
        clip: Clip | None = None
        for source in sources:
            try:
                clip = source.find_clip(keyword, min_duration)
            except ClipSourceError as exc:
                notes.append(f"line {number} ({keyword!r}): {source.name} failed: {exc}")
                continue
            if clip is not None:
                break
            notes.append(f"line {number} ({keyword!r}): {source.name} had no suitable clip")
        if clip is None:
            raise ClipSourceError(f"No clip source produced a clip for line {number} ({keyword!r})")
        clips.append(clip)
    return ClipSelection(clips=clips, notes=notes)


def credits_text(clips: Sequence[Clip]) -> str:
    """Credits for the video description; Pixabay asks to show where videos come from."""
    lines = [f"Video by {c.author} on Pixabay: {c.page_url}" for c in clips if c.source == "pixabay"]
    return "\n".join(dict.fromkeys(lines)) + ("\n" if lines else "")


def main() -> None:
    parser = argparse.ArgumentParser(description="Find a background clip for each script line.")
    parser.add_argument("--script", type=Path, required=True, help="A Script JSON file (from script_loop --save)")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for clips.json and credits.txt")
    parser.add_argument("--min-seconds", type=float, default=DEFAULT_MIN_SECONDS, help="Minimum clip length")
    args = parser.parse_args()

    load_dotenv()
    try:
        script = load_script(args.script)
    except ScriptFileError as exc:
        parser.exit(status=1, message=f"Error: {exc}\n")
    sources, setup_notes = default_sources(args.out)
    selection = fetch_clips(script, sources, args.min_seconds)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "clips.json").write_text(selection.model_dump_json(indent=2), encoding="utf-8")
    (args.out / "credits.txt").write_text(credits_text(selection.clips), encoding="utf-8")

    for number, clip in enumerate(selection.clips, start=1):
        shape = "portrait" if clip.is_portrait else "landscape"
        print(f"{number}. {clip.keyword:<20} {clip.source:<10} {clip.width}x{clip.height} {shape:<9} {clip.path}")
    for note in [*setup_notes, *selection.notes]:
        print(f"Note: {note}")
    print(f"\nSaved {args.out / 'clips.json'} and {args.out / 'credits.txt'}")


if __name__ == "__main__":
    main()
