"""Tests for the dashboard routes, using a temporary run log and FastAPI's test client."""

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shortsforge.dashboard.app import create_app
from shortsforge.pipeline.models import RunRecord
from shortsforge.pipeline.run_log import RunLog


@pytest.fixture
def runs_root(tmp_path: Path) -> Path:
    root = tmp_path / "runs"
    (root / "a").mkdir(parents=True)
    (root / "a" / "short.mp4").write_bytes(b"fake mp4")
    (root / "a" / "script.json").write_text('{"title": "Mob weaknesses"}')
    return root


@pytest.fixture
def client(tmp_path: Path, runs_root: Path) -> TestClient:
    log = RunLog(tmp_path / "runs.db")
    base = dict(started_at=datetime(2026, 12, 7, 17, 20), duration_seconds=82.0, cost_usd=0.0039)
    log.add(RunRecord(topic="Minecraft mobs", status="completed", run_dir=runs_root / "a", score=7, approved=True,
                      video_path=runs_root / "a" / "short.mp4", **base))  # type: ignore[arg-type]  # fmt: skip
    log.add(RunRecord(topic="Outside", status="completed", run_dir=tmp_path, video_path=tmp_path / "runs.db",
                      **base))  # type: ignore[arg-type]  # fmt: skip
    return TestClient(create_app(log, runs_root))


def test_index_shows_runs(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "Minecraft mobs" in response.text and "Outside" in response.text


def test_run_page_shows_script_and_video(client: TestClient) -> None:
    response = client.get("/runs/1")

    assert response.status_code == 200
    assert "Mob weaknesses" in response.text
    assert "/runs/1/video" in response.text


def test_video_is_served(client: TestClient) -> None:
    response = client.get("/runs/1/video")

    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.content == b"fake mp4"


def test_files_outside_the_runs_folder_are_never_served(client: TestClient) -> None:
    assert client.get("/runs/2/video").status_code == 404  # its video_path points at the database
    assert "No video for this run" in client.get("/runs/2").text


def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/runs/99").status_code == 404
    assert client.get("/api/runs/99").status_code == 404


def test_json_api(client: TestClient) -> None:
    runs = client.get("/api/runs").json()
    stats = client.get("/api/stats").json()

    assert [r["topic"] for r in runs] == ["Outside", "Minecraft mobs"]
    assert stats["runs"] == 2 and stats["average_score"] == 7
    assert client.get("/api/runs/1").json()["score"] == 7
