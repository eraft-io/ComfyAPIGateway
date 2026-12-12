"""SQLite-backed job persistence (synchronous, called via ``asyncio.to_thread``)."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    prompt_id     TEXT,
    status        TEXT NOT NULL,
    workflow      TEXT NOT NULL DEFAULT 't2v',
    params        TEXT NOT NULL,
    applied       TEXT NOT NULL,
    progress      REAL NOT NULL DEFAULT 0,
    error         TEXT,
    outputs       TEXT NOT NULL DEFAULT '[]',
    webhook_url   TEXT,
    webhook_state TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    completed_at  REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_prompt ON jobs(prompt_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE TABLE IF NOT EXISTS poem_jobs (
    id                 TEXT PRIMARY KEY,
    title              TEXT,
    poem               TEXT NOT NULL,
    voice              TEXT,
    style              TEXT,
    config             TEXT,
    status             TEXT NOT NULL,
    progress           REAL NOT NULL DEFAULT 0,
    scenes             TEXT NOT NULL DEFAULT '[]',
    output             TEXT,
    error              TEXT,
    storyboard_status  TEXT,
    storyboard_error   TEXT,
    created_at         REAL NOT NULL,
    updated_at         REAL NOT NULL,
    completed_at       REAL
);
CREATE INDEX IF NOT EXISTS idx_poem_status ON poem_jobs(status);
"""

ACTIVE_STATES = {"queued", "running"}
TERMINAL_STATES = {"completed", "failed", "timeout", "cancelled"}


def _now() -> float:
    return time.time()


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    job = dict(row)
    for key in ("params", "applied", "outputs"):
        job[key] = json.loads(job[key]) if job[key] else ([] if key == "outputs" else {})
    return job


def _row_to_poem(row: sqlite3.Row) -> dict[str, Any]:
    job = dict(row)
    job["scenes"] = json.loads(job["scenes"]) if job["scenes"] else []
    job["output"] = json.loads(job["output"]) if job["output"] else None
    job["config"] = json.loads(job["config"]) if job.get("config") else {}
    return job


class JobStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(jobs)")}
        if "workflow" not in columns:
            self._conn.execute("ALTER TABLE jobs ADD COLUMN workflow TEXT NOT NULL DEFAULT 't2v'")
        # poem_jobs: add storyboard status tracking columns
        poem_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(poem_jobs)")}
        if "storyboard_status" not in poem_columns:
            self._conn.execute("ALTER TABLE poem_jobs ADD COLUMN storyboard_status TEXT")
        if "storyboard_error" not in poem_columns:
            self._conn.execute("ALTER TABLE poem_jobs ADD COLUMN storyboard_error TEXT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- writes -------------------------------------------------------------
    def create(
        self,
        params: dict,
        applied: dict,
        prompt_id: str | None,
        status: str = "queued",
        webhook_url: str | None = None,
        workflow: str = "t2v",
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex
        now = _now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO jobs (id, prompt_id, status, workflow, params, applied, progress, outputs,"
                " webhook_url, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id,
                    prompt_id,
                    status,
                    workflow,
                    json.dumps(params, ensure_ascii=False),
                    json.dumps(applied, ensure_ascii=False),
                    0.0,
                    "[]",
                    webhook_url,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return self.get(job_id)  # type: ignore[return-value]

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get(job_id)
        if "outputs" in fields and not isinstance(fields["outputs"], str):
            fields["outputs"] = json.dumps(fields["outputs"], ensure_ascii=False)
        fields["updated_at"] = _now()
        if fields.get("status") in TERMINAL_STATES and "completed_at" not in fields:
            fields["completed_at"] = _now()
        assignments = ", ".join(f"{key} = ?" for key in fields)
        values = list(fields.values()) + [job_id]
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {assignments} WHERE id = ?", values)
            self._conn.commit()
        return self.get(job_id)

    # -- reads --------------------------------------------------------------
    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def by_prompt(self, prompt_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE prompt_id = ? ORDER BY created_at DESC LIMIT 1",
                (prompt_id,),
            ).fetchone()
        return _row_to_job(row) if row else None

    def list(self, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM jobs"
        args: list[Any] = []
        if status:
            query += " WHERE status = ?"
            args.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(query, args).fetchall()
        return [_row_to_job(row) for row in rows]

    def active(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY created_at"
            ).fetchall()
        return [_row_to_job(row) for row in rows]

    # -- poem jobs ----------------------------------------------------------
    def create_poem(
        self,
        poem: str,
        title: str | None = None,
        voice: str | None = None,
        style: str = "free",
        scenes: list | None = None,
        status: str = "queued",
        config: dict | None = None,
    ) -> dict[str, Any]:
        poem_id = uuid.uuid4().hex
        now = _now()
        with self._lock:
            self._conn.execute(
                "INSERT INTO poem_jobs (id, title, poem, voice, style, config, status, progress, scenes,"
                " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    poem_id,
                    title,
                    poem,
                    voice,
                    style,
                    json.dumps(config or {}, ensure_ascii=False),
                    status,
                    0.0,
                    json.dumps(scenes or [], ensure_ascii=False),
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return self.get_poem(poem_id)  # type: ignore[return-value]

    def update_poem(self, poem_id: str, **fields: Any) -> dict[str, Any] | None:
        if not fields:
            return self.get_poem(poem_id)
        for key in ("scenes", "output", "config"):
            if key in fields and not isinstance(fields[key], str):
                fields[key] = json.dumps(fields[key], ensure_ascii=False)
        fields["updated_at"] = _now()
        if fields.get("status") in TERMINAL_STATES and "completed_at" not in fields:
            fields["completed_at"] = _now()
        assignments = ", ".join(f"{key} = ?" for key in fields)
        values = list(fields.values()) + [poem_id]
        with self._lock:
            self._conn.execute(f"UPDATE poem_jobs SET {assignments} WHERE id = ?", values)
            self._conn.commit()
        return self.get_poem(poem_id)

    def get_poem(self, poem_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM poem_jobs WHERE id = ?", (poem_id,)
            ).fetchone()
        return _row_to_poem(row) if row else None

    def list_poem(self, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM poem_jobs"
        args: list[Any] = []
        if status:
            query += " WHERE status = ?"
            args.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(query, args).fetchall()
        return [_row_to_poem(row) for row in rows]

    def delete_poem(self, poem_id: str) -> bool:
        """Remove a poem job record; returns False when the id does not exist."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM poem_jobs WHERE id = ?", (poem_id,))
            self._conn.commit()
        return cur.rowcount > 0