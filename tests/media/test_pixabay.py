"""Tests for the Pixabay clip source. HTTP is mocked with httpx.MockTransport: no network."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from shortsforge.media.clip_source import ClipSourceError
from shortsforge.media.pixabay import (
    SEARCH_CACHE_SECONDS,
    PixabayClipSource,
    PixabayHit,
    choose_hit,
    choose_rendition,
)

API_KEY = "test-pixabay-key"
VIDEO_BYTES = b"fake-mp4-bytes"


def rendition(width: int, height: int, url: str = "https://cdn.pixabay.com/v.mp4", size: int = 1000) -> dict[str, Any]:
    return {"url": url, "width": width, "height": height, "size": size, "thumbnail": "t.jpg"}


def hit(id: int, duration: float = 10, portrait: bool = False) -> dict[str, Any]:
    w, h = (1080, 1920) if portrait else (1920, 1080)
    return {
        "id": id,
        "pageURL": f"https://pixabay.com/videos/id-{id}/",
        "duration": duration,
        "user": "creator",
        "tags": "city, night",
        "videos": {
            "large": rendition(0, 0, url="", size=0),  # Pixabay's "not available" shape
            "medium": rendition(w, h, url=f"https://cdn.pixabay.com/{id}-medium.mp4"),
            "small": rendition(w * 2 // 3, h * 2 // 3, url=f"https://cdn.pixabay.com/{id}-small.mp4"),
            "tiny": rendition(w // 2, h // 2, url=f"https://cdn.pixabay.com/{id}-tiny.mp4"),
        },
    }


class FakePixabay:
    """An httpx transport that answers searches and downloads, and records requests."""

    def __init__(self, hits: list[dict[str, Any]], status: int = 200) -> None:
        self.hits = hits
        self.status = status
        self.searches: list[httpx.Request] = []
        self.downloads: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "pixabay.com":
            self.searches.append(request)
            if self.status != 200:
                return httpx.Response(self.status, text="API rate limit exceeded")
            return httpx.Response(200, json={"total": len(self.hits), "totalHits": len(self.hits), "hits": self.hits})
        self.downloads.append(str(request.url))
        return httpx.Response(200, content=VIDEO_BYTES)

    def source(self, cache_dir: Path, now: float = 1_000_000.0) -> PixabayClipSource:
        client = httpx.Client(transport=httpx.MockTransport(self.handler))
        return PixabayClipSource(API_KEY, cache_dir, http=client, now=lambda: now)


def test_find_clip_downloads_and_returns_credits(tmp_path: Path) -> None:
    fake = FakePixabay([hit(1)])

    clip = fake.source(tmp_path).find_clip("city night", min_duration=5)

    assert clip is not None
    assert clip.path.read_bytes() == VIDEO_BYTES
    assert (clip.width, clip.height, clip.source) == (1920, 1080, "pixabay")
    assert clip.page_url == "https://pixabay.com/videos/id-1/"
    assert clip.author == "creator"
    params = fake.searches[0].url.params
    assert params["q"] == "city night"
    assert params["key"] == API_KEY
    assert fake.downloads == ["https://cdn.pixabay.com/1-medium.mp4"]  # sharp enough, not the biggest


def test_no_results_returns_none(tmp_path: Path) -> None:
    assert FakePixabay([]).source(tmp_path).find_clip("zzz", min_duration=5) is None


def test_search_is_cached_for_24_hours(tmp_path: Path) -> None:
    fake = FakePixabay([hit(1)])
    fake.source(tmp_path, now=1_000_000).search("lava")
    fake.source(tmp_path, now=1_000_000 + SEARCH_CACHE_SECONDS - 1).search("lava")
    assert len(fake.searches) == 1

    fake.source(tmp_path, now=1_000_000 + SEARCH_CACHE_SECONDS + 1).search("lava")
    assert len(fake.searches) == 2


def test_downloaded_video_is_reused(tmp_path: Path) -> None:
    fake = FakePixabay([hit(1)])
    fake.source(tmp_path).find_clip("lava", 5)
    fake.source(tmp_path).find_clip("lava", 5)  # a new run: same video already on disk
    assert len(fake.downloads) == 1


def test_same_video_not_used_twice_in_one_run(tmp_path: Path) -> None:
    source = FakePixabay([hit(1), hit(2)]).source(tmp_path)
    first = source.find_clip("city", 5)
    second = source.find_clip("city", 5)
    assert first is not None and second is not None
    assert first.path != second.path


def test_rate_limit_raises_without_leaking_key(tmp_path: Path) -> None:
    with pytest.raises(ClipSourceError, match="rate limit") as exc_info:
        FakePixabay([], status=429).source(tmp_path).find_clip("city", 5)
    assert API_KEY not in str(exc_info.value)


def test_network_error_raises_without_leaking_key(tmp_path: Path) -> None:
    def broken(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}")  # the URL holds the key

    source = PixabayClipSource(API_KEY, tmp_path, http=httpx.Client(transport=httpx.MockTransport(broken)))
    with pytest.raises(ClipSourceError) as exc_info:
        source.find_clip("city", 5)
    assert API_KEY not in str(exc_info.value)
    assert exc_info.value.__cause__ is None  # the original error (with the URL) is not chained


def test_bad_response_shape_raises(tmp_path: Path) -> None:
    def odd(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"hits": [{"id": "oops"}]})

    source = PixabayClipSource(API_KEY, tmp_path, http=httpx.Client(transport=httpx.MockTransport(odd)))
    with pytest.raises(ClipSourceError, match="unexpected response"):
        source.find_clip("city", 5)


def test_choose_hit_prefers_portrait_and_long_enough() -> None:
    hits = [PixabayHit.model_validate(h) for h in (hit(1, duration=3), hit(2), hit(3, portrait=True))]
    assert choose_hit(hits, min_duration=5, exclude=set()).id == 3  # type: ignore[union-attr]
    assert choose_hit(hits, min_duration=5, exclude={3}).id == 2  # type: ignore[union-attr]
    assert choose_hit(hits, min_duration=60, exclude=set()) is None


def test_choose_rendition_falls_back_to_largest_available() -> None:
    small_only = PixabayHit.model_validate(
        {**hit(1), "videos": {"tiny": rendition(640, 360), "small": rendition(960, 540)}}
    )
    chosen = choose_rendition(small_only)
    assert chosen is not None and chosen.width == 960


def test_cache_file_does_not_store_the_key(tmp_path: Path) -> None:
    FakePixabay([hit(1)]).source(tmp_path).search("city")
    for cache_file in (tmp_path / "pixabay" / "searches").glob("*.json"):
        assert API_KEY not in cache_file.read_text(encoding="utf-8")
        assert "fetched_at" in json.loads(cache_file.read_text(encoding="utf-8"))
