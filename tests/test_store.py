"""JobStore CRUD behaviour."""

from __future__ import annotations

import pytest

from app.store import JobStore


@pytest.fixture()
def store(tmp_path):
    s = JobStore(tmp_path / "jobs.sqlite3")
    yield s
    s.close()


def test_create_and_get(store):
    job = store.create({"prompt": "hi"}, {"prompt": "hi"}, "pid-1", webhook_url="http://x")
    assert job["status"] == "queued"
    assert job["prompt_id"] == "pid-1"
    assert job["params"] == {"prompt": "hi"}
    assert job["outputs"] == []
    fetched = store.get(job["id"])
    assert fetched["id"] == job["id"]
    assert fetched["webhook_url"] == "http://x"


def test_update_terminal_sets_completed_at(store):
    job = store.create({}, {}, "pid")
    assert job["completed_at"] is None
    updated = store.update(job["id"], status="completed", progress=1.0, outputs=[{"filename": "a.mp4"}])
    assert updated["status"] == "completed"
    assert updated["progress"] == 1.0
    assert updated["outputs"] == [{"filename": "a.mp4"}]
    assert updated["completed_at"] is not None


def test_by_prompt(store):
    job = store.create({}, {}, "pid-xyz")
    assert store.by_prompt("pid-xyz")["id"] == job["id"]
    assert store.by_prompt("missing") is None


def test_list_and_active(store):
    a = store.create({}, {}, "p1")
    b = store.create({}, {}, "p2")
    store.update(b["id"], status="completed")
    active = store.active()
    assert [j["id"] for j in active] == [a["id"]]
    assert len(store.list()) == 2
    assert len(store.list(status="completed")) == 1


def test_get_missing(store):
    assert store.get("nope") is None