"""The ClipSource interface: anything that can turn a keyword into a background clip.

Providers (Pixabay, a generated background, Pexels later) all implement it, so the
pipeline can try them in order and never depends on one outside service.
"""

from pathlib import Path
from typing import Protocol

from shortsforge.media.models import Clip


class ClipSourceError(RuntimeError):
    """A provider failed (network, rate limit, bad response). The next source is tried."""


class ClipSource(Protocol):
    name: str

    def find_clip(self, keyword: str, min_duration: float, out_dir: Path) -> Clip | None:
        """Return a clip for `keyword` at least `min_duration` seconds long, saved under `out_dir`.

        Returns None when the provider has nothing suitable; raises ClipSourceError on failure.
        """
        ...
