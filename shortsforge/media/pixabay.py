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
# A keyword word must match a tag at least this well: 1/position, so one of the first 2 tags.
# (At 1/3, "fireball flying" matched soap bubbles tagged "bubbles, soap bubbles, flying".)
MIN_RELEVANCE = 1 / 2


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
    tags: str = ""  # comma-separated, main subject first, e.g. "lion, big cat, wildlife"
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


def _normalize(word: str) -> str:
    """Lowercase and drop a common ending, so "cats" matches "cat" and "walking" matches "walk"."""
    word = word.lower().strip()
    for suffix in ("ing", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def relevance(hit: PixabayHit, keyword: str) -> float:
    """How well a clip's tags match the keyword. Pixabay lists the main subject first, so a
    match on tag n is worth 1/n: a house cat tagged "cat, ..." beats a lion tagged "lion, ..., cat"."""
    tags = [" ".join(_normalize(w) for w in tag.split()) for tag in hit.tags.split(",") if tag.strip()]
    words = [_normalize(w) for w in keyword.split()]
    targets = dict.fromkeys([*words, " ".join(words)] if len(words) > 1 else words)  # each word, plus the phrase
    score = 0.0
    for target in targets:
        if target in tags:
            score += 1 / (tags.index(target) + 1)
    return score


def choose_hit(hits: list[PixabayHit], keyword: str, min_duration: float, exclude: set[int]) -> PixabayHit | None:
    """The most relevant long-enough clip not used yet; None if nothing is relevant enough.

    Relevance comes first. Portrait only breaks ties, because landscape clips are cropped
    to 9:16 anyway, and a well-matched landscape clip beats an off-topic portrait one.
    """
    candidates = [h for h in hits if h.duration >= min_duration and h.id not in exclude and choose_rendition(h)]
    scored = [(relevance(h, keyword), h) for h in candidates]
    relevant = [(score, h) for score, h in scored if score >= MIN_RELEVANCE]
    if not relevant:
        return None

    def is_portrait(hit: PixabayHit) -> bool:
        rendition = choose_rendition(hit)
        return rendition is not None and rendition.height > rendition.width

    # sorted() is stable, so equal clips keep Pixabay's popularity order.
    return sorted(relevant, key=lambda pair: (-pair[0], not is_portrait(pair[1])))[0][1]


def search_queries(keyword: str) -> list[str]:
    """The full keyword first, then each word alone (e.g. "fireball flying" -> "fireball", "flying")."""
    words = keyword.split()
    return list(dict.fromkeys([keyword, *words])) if len(words) > 1 else [keyword]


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
        """A relevant clip for `keyword`, or None so the next ClipSource (a generated background) is used."""
        hit = None
        for query in search_queries(keyword):
            hit = choose_hit(self.search(query), keyword, min_duration, self._used)
            if hit is not None:
                break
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
