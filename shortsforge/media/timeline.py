"""Timeline: when each background clip is on screen, driven by the narration's word timings."""

from collections.abc import Sequence

from pydantic import BaseModel, Field

from shortsforge.agents.models import Script
from shortsforge.media.models import Captions, Clip

TAIL_SECONDS = 0.6  # keep the last clip on screen briefly after the final word


class TimelineError(RuntimeError):
    """The script, captions and clips don't fit together."""


class Segment(BaseModel):
    """One clip and the time span it covers in the final video."""

    clip: Clip
    start: float = Field(ge=0)
    end: float = Field(gt=0)

    @property
    def duration(self) -> float:
        return self.end - self.start


def line_start_times(script: Script, captions: Captions) -> list[float]:
    """When each script line starts being spoken, from the aligned caption words."""
    counts = [len(script.hook.split()), *(len(line.text.split()) for line in script.lines)]
    if sum(counts) != len(captions.words):
        raise TimelineError(
            f"The captions have {len(captions.words)} words but the script has {sum(counts)}. "
            "They were made from different scripts: re-run narrate for this script."
        )
    starts: list[float] = []
    index = counts[0]  # skip the hook's words
    for count in counts[1:]:
        starts.append(captions.words[index].start)
        index += count
    return starts


def build_timeline(script: Script, captions: Captions, clips: Sequence[Clip]) -> list[Segment]:
    """One segment per line. The first clip also covers the hook (the hook has no keyword)."""
    if len(clips) != len(script.lines):
        raise TimelineError(
            f"There are {len(clips)} clips for {len(script.lines)} script lines: re-run the clips step for this script."
        )
    starts = line_start_times(script, captions)
    starts[0] = 0.0
    total = captions.audio_duration + TAIL_SECONDS
    ends = [*starts[1:], total]
    segments: list[Segment] = []
    for clip, start, end in zip(clips, starts, ends, strict=True):
        if end <= start:
            raise TimelineError(f"Line for {clip.keyword!r} has no screen time ({start:.2f}s to {end:.2f}s)")
        segments.append(Segment(clip=clip, start=start, end=end))
    return segments
