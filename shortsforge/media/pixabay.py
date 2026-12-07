"""Pixabay video search: finds and downloads a free stock clip for a keyword.

API docs: https://pixabay.com/api/docs/#api_search_videos
Pixabay's terms require search results to be cached for 24 hours, so searches are
stored on disk, and downloaded videos are reused across runs.
"""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError

from shortsforge.media.clip_source import ClipSourceError
from shortsforge.media.models import Clip

API_URL = "https://pixabay.com/api/videos/"
SEARCH_CACHE_SECONDS = 24 * 60 * 60
TARGET_SHORT_SIDE = 1080  # a 1080x1920 Short needs at least 1080 px on the short side
RENDITIONS = ("tiny", "small", "medium", "large")  # smallest to largest


class PixabayRendition(BaseModel):
    url: str
    width: int
    height: int
    size: int


class PixabayHit(BaseModel):
    id: int
    pageURL: str
    duration: float
    user: str
    videos: dict[str, PixabayRendition]


class PixabaySearch(BaseModel):
    hits: list[PixabayHit]


def choose_rendition(hit: PixabayHit) -> PixabayRendition | None:
    """The smallest download that is still sharp enough; the largest one if none is."""
    available = [hit.videos[k] for k in RENDITIONS if k in hit.videos and hit.videos[k].url and hit.videos[k].size > 0]
    if not available:
        return None
    for rendition in available:
        if min(rendition.width, rendition.height) >= TARGET_SHORT_SIDE:
            return rendition
    return available[-1]


def choose_hit(hits: list[PixabayHit], min_duration: float, exclude: set[int]) -> PixabayHit | None:
    """Pick a long-enough clip not used yet. Portrait clips first, then Pixabay's popularity order."""
    candidates = [h for h in hits if h.duration >= min_duration and h.id not in exclude and choose_rendition(h)]
    portrait = [h for h in candidates if (r := choose_rendition(h)) and r.height > r.width]
    return (portrait or candidates or [None])[0]


class PixabayClipSource:
    """ClipSource backed by the Pixabay video API."""

    name = "pixabay"

    def __init__(
        self,
        api_key: str,
        cache_dir: Path,
        http: httpx.Client | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        self._api_key = api_key
        self._search_dir = cache_dir / "pixabay" / "searches"
        self._video_dir = cache_dir / "pixabay" / "videos"
        self._http = http or httpx.Client(timeout=30.0, follow_redirects=True)
        self._now = now
        self._used: set[int] = set()  # don't reuse the same video for two lines of one Short

    def find_clip(self, keyword: str, min_duration: float) -> Clip | None:
        hit = choose_hit(self.search(keyword), min_duration, self._used)
        if hit is None:
            return None
        rendition = choose_rendition(hit)
        assert rendition is not None  # choose_hit only returns hits that have one
        path = self._video_dir / f"{hit.id}_{rendition.width}x{rendition.height}.mp4"
        if not path.exists():
            self._download(rendition.url, path)
        self._used.add(hit.id)
        return Clip(
            keyword=keyword,
            path=path,
            source="pixabay",
            width=rendition.width,
            height=rendition.height,
            duration=hit.duration,
            page_url=hit.pageURL,
            author=hit.user,
        )

    def search(self, keyword: str) -> list[PixabayHit]:
        """Search Pixabay, using a cached result if it is less than 24 hours old."""
        cache_file = self._search_dir / f"{hashlib.sha1(keyword.lower().encode()).hexdigest()}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if self._now() - cached["fetched_at"] < SEARCH_CACHE_SECONDS:
                return PixabaySearch.model_validate(cached["response"]).hits

        params = {"key": self._api_key, "q": keyword, "video_type": "film", "safesearch": "true", "per_page": 20}
        data = self._get_json(params, keyword)
        try:
            hits = PixabaySearch.model_validate(data).hits
        except ValidationError as exc:
            raise ClipSourceError(f"Pixabay returned an unexpected response for {keyword!r}: {exc}") from exc

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({"fetched_at": self._now(), "response": data}), encoding="utf-8")
        return hits

    def _get_json(self, params: dict[str, str | int], keyword: str) -> object:
        # Error messages never include the request URL: it contains the API key.
        try:
            response = self._http.get(API_URL, params=params)
        except httpx.HTTPError as exc:
            raise ClipSourceError(f"Pixabay request failed for {keyword!r}: {type(exc).__name__}") from None
        if response.status_code == 429:
            raise ClipSourceError("Pixabay rate limit reached (100 requests per minute); try again shortly")
        if response.status_code != 200:
            raise ClipSourceError(f"Pixabay returned HTTP {response.status_code}: {response.text[:200]}")
        return response.json()

    def _download(self, url: str, path: Path) -> None:
        """Stream the video to a temp file, then rename, so a failed download leaves no half file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        try:
            with self._http.stream("GET", url) as response:
                response.raise_for_status()
                with partial.open("wb") as file:
                    for chunk in response.iter_bytes():
                        file.write(chunk)
        except httpx.HTTPError as exc:
            partial.unlink(missing_ok=True)
            raise ClipSourceError(f"Pixabay video download failed: {type(exc).__name__}") from None
        partial.rename(path)
