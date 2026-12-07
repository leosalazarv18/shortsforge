"""SQLite log of every pipeline run: status, score, tokens, cost, timing and errors.

CLI:
    python -m shortsforge.pipeline.run_log          # latest runs
    python -m shortsforge.pipeline.run_log --limit 50
"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from shortsforge.pipeline.models import RunRecord

DEFAULT_DB_PATH = Path("output/runs.db")

# Column order follows RunRecord, so the table and the model can't drift apart silently.
_COLUMN_TYPES = {
    "topic": "TEXT NOT NULL",
    "status": "TEXT NOT NULL",
    "started_at": "TEXT NOT NULL",
    "duration_seconds": "REAL NOT NULL",
    "run_dir": "TEXT NOT NULL",
    "title": "TEXT",
    "score": "INTEGER",
    "approved": "INTEGER",
    "rewrites": "INTEGER",
    "feedback": "TEXT",
    "llm_calls": "INTEGER NOT NULL",
    "input_tokens": "INTEGER NOT NULL",
    "output_tokens": "INTEGER NOT NULL",
    "cost_usd": "REAL NOT NULL",
    "audio_seconds": "REAL",
    "video_path": "TEXT",
    "error": "TEXT",
}
COLUMNS = list(_COLUMN_TYPES)
assert COLUMNS == [name for name in RunRecord.model_fields if name != "id"], "run_log columns out of sync with RunRecord"


class RunLog:
    """Stores RunRecords in one SQLite table. Opens a short connection per call, so it is safe to share."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        columns = ", ".join(f"{name} {kind}" for name, kind in _COLUMN_TYPES.items())
        with closing(self._connect()) as conn, conn:
            conn.execute(f"CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, {columns})")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, record: RunRecord) -> RunRecord:
        """Insert a run and return it with its new id."""
        values = record.model_dump(mode="json", exclude={"id"})
        placeholders = ", ".join("?" for _ in COLUMNS)
        with closing(self._connect()) as conn, conn:  # parameterised: topics and errors can't break the SQL
            cursor = conn.execute(
                f"INSERT INTO runs ({', '.join(COLUMNS)}) VALUES ({placeholders})", [values[name] for name in COLUMNS]
            )
        return record.model_copy(update={"id": cursor.lastrowid})

    def latest(self, limit: int = 20) -> list[RunRecord]:
        """Most recent runs first."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [RunRecord.model_validate(dict(row)) for row in rows]

    def all_runs(self) -> list[RunRecord]:
        """Every run, oldest first (for totals and trends)."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY id").fetchall()
        return [RunRecord.model_validate(dict(row)) for row in rows]

    def get(self, run_id: int) -> RunRecord | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return RunRecord.model_validate(dict(row)) if row else None


def format_row(record: RunRecord) -> str:
    score = f"{record.score}/10" if record.score is not None else "-"
    return (
        f"{record.id:>4}  {record.started_at:%Y-%m-%d %H:%M}  {record.status:<9}  {score:>5}  "
        f"${record.cost_usd:.4f}  {record.duration_seconds:>5.0f}s  {record.topic[:45]}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the latest pipeline runs.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help=f"Run log database (default {DEFAULT_DB_PATH})")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    if not args.db.is_file():
        parser.exit(status=1, message=f"No run log at {args.db} yet. Make one with: python -m shortsforge.pipeline.run \"topic\"\n")
    records = RunLog(args.db).latest(args.limit)
    print("  id  started           status     score  cost     time    topic")
    for record in records:
        print(format_row(record))
        if record.error:
            print(f"      error: {record.error}")
    total = sum(r.cost_usd for r in records)
    print(f"\n{len(records)} run(s) shown, LLM cost ${total:.4f}")


if __name__ == "__main__":
    main()
