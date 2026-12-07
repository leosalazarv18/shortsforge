"""Totals across logged runs, shown at the top of the dashboard."""

from collections.abc import Sequence

from pydantic import BaseModel, Field

from shortsforge.pipeline.models import RunRecord


class RunStats(BaseModel):
    runs: int = Field(ge=0)
    completed: int = Field(ge=0)
    rejected: int = Field(ge=0)
    failed: int = Field(ge=0)
    approval_rate: float | None = Field(description="Share of reviewed runs whose script passed, 0-1.")
    average_score: float | None
    average_audio_seconds: float | None = Field(description="Mean narration length of runs that made audio.")
    total_cost_usd: float = Field(ge=0)
    total_tokens: int = Field(ge=0)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(records: Sequence[RunRecord]) -> RunStats:
    """Failed runs may have no score, so averages only use runs that got that far."""
    scores = [r.score for r in records if r.score is not None]
    reviewed = [r.approved for r in records if r.approved is not None]
    return RunStats(
        runs=len(records),
        completed=sum(r.status == "completed" for r in records),
        rejected=sum(r.status == "rejected" for r in records),
        failed=sum(r.status == "failed" for r in records),
        approval_rate=_mean([float(a) for a in reviewed]),
        average_score=_mean(scores),
        average_audio_seconds=_mean([r.audio_seconds for r in records if r.audio_seconds is not None]),
        total_cost_usd=sum(r.cost_usd for r in records),
        total_tokens=sum(r.input_tokens + r.output_tokens for r in records),
    )
