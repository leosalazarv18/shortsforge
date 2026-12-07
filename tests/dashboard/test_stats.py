"""Tests for dashboard totals."""

from datetime import datetime
from pathlib import Path

import pytest

from shortsforge.dashboard.stats import summarize
from shortsforge.pipeline.models import RunRecord


def rec(status: str, score: int | None = None, approved: bool | None = None, cost: float = 0.0,
        audio: float | None = None) -> RunRecord:  # fmt: skip
    return RunRecord(topic="t", status=status, started_at=datetime(2026, 12, 7), duration_seconds=1.0,  # type: ignore[arg-type]
                     run_dir=Path("r"), score=score, approved=approved, cost_usd=cost, audio_seconds=audio,
                     input_tokens=100, output_tokens=20)  # fmt: skip


def test_summary_counts_and_averages_skip_missing_values() -> None:
    stats = summarize([
        rec("completed", score=8, approved=True, cost=0.004, audio=30.0),
        rec("rejected", score=5, approved=False, cost=0.007),
        rec("failed"),  # failed before review: no score, no approval
    ])  # fmt: skip

    assert (stats.runs, stats.completed, stats.rejected, stats.failed) == (3, 1, 1, 1)
    assert stats.approval_rate == pytest.approx(0.5)
    assert stats.average_score == pytest.approx(6.5)
    assert stats.average_audio_seconds == pytest.approx(30.0)
    assert stats.total_cost_usd == pytest.approx(0.011)
    assert stats.total_tokens == 360


def test_empty_log_has_no_averages() -> None:
    stats = summarize([])

    assert stats.runs == 0
    assert stats.approval_rate is None and stats.average_score is None
