"""FastAPI dashboard over the run log: a runs table, a page per run, and a JSON API.

CLI:
    python -m shortsforge.dashboard.app            # http://127.0.0.1:8000
"""

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from shortsforge.dashboard.pages import index_page, run_page
from shortsforge.dashboard.stats import RunStats, summarize
from shortsforge.pipeline.models import RunRecord
from shortsforge.pipeline.run import DEFAULT_RUNS_DIR
from shortsforge.pipeline.run_log import DEFAULT_DB_PATH, RunLog

RECENT_RUNS = 200


def create_app(log: RunLog, runs_root: Path = DEFAULT_RUNS_DIR) -> FastAPI:
    """Build the app around a run log, so tests can pass a temporary database."""
    app = FastAPI(title="ShortsForge dashboard")
    root = runs_root.resolve()

    def get_record(run_id: int) -> RunRecord:
        record = log.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"No run #{run_id}")
        return record

    def safe_file(path: Path | None) -> Path | None:
        """Only serve files inside the runs folder: a path stored in the database is never trusted blindly."""
        if path is None:
            return None
        resolved = path.resolve()
        return resolved if resolved.is_relative_to(root) and resolved.is_file() else None

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return index_page(log.latest(RECENT_RUNS), summarize(log.all_runs()))

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_detail(run_id: int) -> str:
        record = get_record(run_id)
        script_file = safe_file(record.run_dir / "script.json")
        script = script_file.read_text(encoding="utf-8") if script_file else None
        return run_page(record, script, has_video=safe_file(record.video_path) is not None)

    @app.get("/runs/{run_id}/video")
    def run_video(run_id: int) -> FileResponse:
        video = safe_file(get_record(run_id).video_path)
        if video is None:
            raise HTTPException(status_code=404, detail=f"Run #{run_id} has no video")
        return FileResponse(video, media_type="video/mp4")

    @app.get("/api/runs")
    def api_runs(limit: int = 50) -> list[RunRecord]:
        return log.latest(max(1, min(limit, RECENT_RUNS)))

    @app.get("/api/runs/{run_id}")
    def api_run(run_id: int) -> RunRecord:
        return get_record(run_id)

    @app.get("/api/stats")
    def api_stats() -> RunStats:
        return summarize(log.all_runs())

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the ShortsForge run dashboard.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help=f"Run log database (default {DEFAULT_DB_PATH})")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # 127.0.0.1 only: the dashboard has no login, so it is not exposed to the network.
    uvicorn.run(create_app(RunLog(args.db)), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
