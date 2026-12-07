"""Tests for the SQLite run log. Uses a temporary database file; no network."""

from datetime import datetime
from pathlib import Path

from shortsforge.pipeline.models import RunRecord
from shortsforge.pipeline.run_log import COLUMNS, RunLog, format_row


def record(topic: str = "3 GTA VI details", **changes: object) -> RunRecord:
    base = RunRecord(
        topic=topic,
        status="completed",
        started_at=datetime(2026, 12, 7, 15, 30),
        duration_seconds=95.2,
        run_dir=Path("output/runs/x"),
        title="A title",
        score=8,
        approved=True,
        rewrites=1,
        feedback="Good hook.",
        llm_calls=4,
        input_tokens=12000,
        output_tokens=3000,
        cost_usd=0.0027,
        audio_seconds=34.1,
        video_path=Path("output/runs/x/short.mp4"),
    )
    return base.model_copy(update=changes)


def test_round_trip_keeps_every_field(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "runs.db")

    saved = log.add(record())

    assert saved.id == 1
    assert log.get(1) == saved


def test_latest_returns_newest_first_and_respects_limit(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "runs.db")
    for n in range(3):
        log.add(record(topic=f"topic {n}"))

    assert [r.topic for r in log.latest(limit=2)] == ["topic 2", "topic 1"]


def test_failed_run_with_empty_fields_round_trips(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "runs.db")
    failed = RunRecord(topic="t", status="failed", started_at=datetime(2026, 12, 7), duration_seconds=3.0,
                       run_dir=Path("output/runs/t"), error="ReviewError: bad JSON twice")  # fmt: skip

    saved = log.add(failed)

    assert log.get(saved.id or 0) == saved
    assert log.get(999) is None


def test_data_persists_across_connections_and_sql_in_topic_is_harmless(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "runs.db"
    RunLog(db).add(record(topic="x'); DROP TABLE runs; --"))

    assert RunLog(db).latest()[0].topic == "x'); DROP TABLE runs; --"


def test_columns_match_the_model() -> None:
    assert COLUMNS == [name for name in RunRecord.model_fields if name != "id"]


def test_format_row_shows_score_cost_and_topic() -> None:
    row = format_row(record().model_copy(update={"id": 7}))

    assert "8/10" in row and "$0.0027" in row and "3 GTA VI details" in row


def test_all_runs_returns_oldest_first(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "runs.db")
    for n in range(3):
        log.add(record(topic=f"topic {n}"))

    assert [r.topic for r in log.all_runs()] == ["topic 0", "topic 1", "topic 2"]
