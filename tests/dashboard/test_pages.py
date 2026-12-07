"""Tests for dashboard HTML, especially that database text is escaped."""

from datetime import datetime
from pathlib import Path

from shortsforge.dashboard.pages import index_page, run_page
from shortsforge.dashboard.stats import summarize
from shortsforge.pipeline.models import RunRecord

EVIL = "<script>alert(1)</script>"


def rec(**changes: object) -> RunRecord:
    base = RunRecord(id=3, topic="GTA VI facts", status="completed", started_at=datetime(2026, 12, 7, 17, 20),
                     duration_seconds=82.0, run_dir=Path("output/runs/x"), score=7, approved=True, rewrites=1,
                     feedback="Good hook.", cost_usd=0.0039)  # fmt: skip
    return base.model_copy(update=changes)


def test_index_lists_runs_with_links_and_totals() -> None:
    records = [rec()]
    html = index_page(records, summarize(records))

    assert "href='/runs/3'" in html
    assert "GTA VI facts" in html and "7/10" in html and "$0.0039" in html
    assert "100%" in html  # approval rate card


def test_index_without_runs_explains_how_to_make_one() -> None:
    assert "No runs yet" in index_page([], summarize([]))


def test_topic_feedback_error_and_script_are_escaped() -> None:
    record = rec(topic=EVIL, feedback=EVIL, error=EVIL, status="failed")

    pages = [index_page([record], summarize([record])), run_page(record, script_json=EVIL, has_video=False)]

    for html in pages:
        assert EVIL not in html
        assert "&lt;script&gt;" in html


def test_run_page_shows_video_only_when_there_is_one() -> None:
    assert "<video" in run_page(rec(), None, has_video=True)
    assert "No video for this run" in run_page(rec(), None, has_video=False)
