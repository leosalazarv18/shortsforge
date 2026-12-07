"""Caption images: each subtitle drawn as a transparent PNG with Pillow.

ffmpeg's text filters (subtitles, drawtext) need extra libraries that many builds,
including Homebrew's, leave out. Drawing captions as images and overlaying them only
needs ffmpeg's basic overlay filter, so assembly works with any ffmpeg.
"""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_SIZE = 100
STROKE_WIDTH = 9
MAX_TEXT_WIDTH = 960  # leaves a 60 px margin each side of a 1080 px frame
LINE_SPACING = 12
PADDING = STROKE_WIDTH + 6

FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",  # macOS
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",  # Debian/Ubuntu
    "C:/Windows/Fonts/arialbd.ttf",  # Windows
)

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def load_font(size: int = FONT_SIZE) -> Font:
    """CAPTION_FONT from .env if set, else a common bold font, else Pillow's built-in font."""
    candidates = [os.environ.get("CAPTION_FONT", ""), *FONT_CANDIDATES]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Font) -> float:
    left, _, right, _ = draw.textbbox((0, 0), text, font=font, stroke_width=STROKE_WIDTH)
    return right - left


def wrap_text(text: str, font: Font, max_width: int = MAX_TEXT_WIDTH) -> list[str]:
    """Split text into lines that fit `max_width` pixels (a single long word stays whole)."""
    draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and _text_width(draw, candidate, font) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def render_caption(text: str, path: Path, font: Font | None = None) -> tuple[int, int]:
    """Draw white text with a black outline on a transparent background. Returns (width, height)."""
    font = font or load_font()
    lines = wrap_text(text, font)
    block = "\n".join(lines)
    measure = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    left, top, right, bottom = measure.multiline_textbbox(
        (0, 0), block, font=font, stroke_width=STROKE_WIDTH, spacing=LINE_SPACING, align="center"
    )
    width, height = int(right - left) + 2 * PADDING, int(bottom - top) + 2 * PADDING
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ImageDraw.Draw(image).multiline_text(
        (PADDING - left, PADDING - top),
        block,
        font=font,
        fill="white",
        stroke_width=STROKE_WIDTH,
        stroke_fill="black",
        spacing=LINE_SPACING,
        align="center",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return width, height
