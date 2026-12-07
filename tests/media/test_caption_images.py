"""Tests for drawing caption PNGs with Pillow (local, no network)."""

from pathlib import Path

import pytest
from PIL import Image

from shortsforge.media import caption_images
from shortsforge.media.caption_images import MAX_TEXT_WIDTH, load_font, render_caption, wrap_text


def test_renders_transparent_png_with_visible_text(tmp_path: Path) -> None:
    path = tmp_path / "c.png"

    width, height = render_caption("the jail cell?", path)

    image = Image.open(path)
    assert image.mode == "RGBA" and image.size == (width, height)
    assert image.getpixel((0, 0))[3] == 0  # transparent corner
    assert image.getbbox() is not None  # something was drawn
    assert width <= 1080


def test_long_caption_wraps_onto_more_lines(tmp_path: Path) -> None:
    font = load_font()
    lines = wrap_text("Pairing a road song with a cell says this story is about getting out", font)
    assert len(lines) > 1

    _, short_h = render_caption("Boom.", tmp_path / "a.png", font)
    width, tall_h = render_caption(" ".join(lines), tmp_path / "b.png", font)
    assert tall_h > short_h
    assert width <= MAX_TEXT_WIDTH + 2 * caption_images.PADDING


def test_falls_back_to_builtin_font_when_none_found(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(caption_images, "FONT_CANDIDATES", ("/no/such/font.ttf",))
    monkeypatch.delenv("CAPTION_FONT", raising=False)

    font = load_font()

    assert render_caption("Hi", tmp_path / "c.png", font)[0] > 0


def test_caption_font_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAPTION_FONT", "/no/such/font.ttf")  # missing: ignored, next candidate used
    assert load_font() is not None
