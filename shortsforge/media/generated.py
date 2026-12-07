"""Fallback clip source: an animated colour gradient made locally with ffmpeg.

Needs no API key and no network, so it never leaves a line without a background.
"""

import hashlib
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from shortsforge.media.clip_source import ClipSourceError
from shortsforge.media.models import Clip

WIDTH, HEIGHT, FPS = 1080, 1920, 30

# Dark, saturated colour pairs that keep white captions readable.
PALETTES: tuple[tuple[str, str], ...] = (
    ("0x1e3a8a", "0x9333ea"),  # blue -> purple
    ("0x7f1d1d", "0xea580c"),  # dark red -> orange
    ("0x064e3b", "0x0891b2"),  # dark green -> teal
    ("0x312e81", "0xdb2777"),  # indigo -> pink
    ("0x0f172a", "0x2563eb"),  # night -> blue
)

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[bytes]]


def _run_ffmpeg(cmd: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, capture_output=True, check=False)


def palette_for(keyword: str) -> tuple[str, str]:
    """Same keyword -> same colours (hashlib, not hash(): stable across runs)."""
    index = int(hashlib.md5(keyword.lower().encode()).hexdigest(), 16) % len(PALETTES)
    return PALETTES[index]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "clip"


def build_command(keyword: str, duration: float, out_path: Path) -> list[str]:
    c0, c1 = palette_for(keyword)
    source = f"gradients=s={WIDTH}x{HEIGHT}:r={FPS}:d={duration}:c0={c0}:c1={c1}:nb_colors=2:speed=0.02"
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", source,
        "-t", f"{duration}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
        str(out_path),
    ]  # fmt: skip


class GeneratedBackground:
    """ClipSource that renders a vertical gradient clip for any keyword."""

    name = "generated"

    def __init__(self, out_dir: Path, run: Runner = _run_ffmpeg) -> None:
        self._out_dir = out_dir
        self._run = run

    def find_clip(self, keyword: str, min_duration: float) -> Clip:
        if shutil.which("ffmpeg") is None:
            raise ClipSourceError("ffmpeg is not installed; install it with: brew install ffmpeg")
        duration = max(min_duration, 1.0)
        self._out_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._out_dir / f"generated_{slugify(keyword)}.mp4"
        result = self._run(build_command(keyword, duration, out_path))
        if result.returncode != 0:
            error = result.stderr.decode(errors="replace").strip()[-300:]
            raise ClipSourceError(f"ffmpeg could not generate a background: {error}")
        return Clip(
            keyword=keyword, path=out_path, source="generated", width=WIDTH, height=HEIGHT, duration=duration
        )
