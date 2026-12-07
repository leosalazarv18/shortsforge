"""The ClipSource interface: anything that can turn a keyword into a background clip.

Providers (Pixabay, a generated background, Pexels later) all implement it, so the
pipeline can try them in order and never depends on one outside service.
"""

from typing import Protocol

from shortsforge.media.models import Clip


class ClipSourceError(RuntimeError):
    """A provider failed (network, rate limit, bad response). The next source is tried."""


class ClipSource(Protocol):
    name: str

    def find_clip(self, keyword: str, min_duration: float) -> Clip | None:
        """Return a clip for `keyword` at least `min_duration` seconds long, saved to disk.

        Each source decides where its files go (set when it is created).
        Returns None when the provider has nothing suitable; raises ClipSourceError on failure.
        """
        ...
