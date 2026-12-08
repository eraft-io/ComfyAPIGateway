"""Shared test fixtures and paths."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / "workflows" / "video_minimax_h3_t2v_me.json"
REFERENCE_PATH = ROOT / "post.json"
OBJECT_INFO_PATH = Path(__file__).parent / "fixtures" / "object_info.json"


@pytest.fixture(scope="session")
def workflow_json() -> dict:
    return json.loads(WORKFLOW_PATH.read_text("utf-8"))


@pytest.fixture(scope="session")
def object_info() -> dict:
    return json.loads(OBJECT_INFO_PATH.read_text("utf-8"))


@pytest.fixture(scope="session")
def reference() -> dict:
    return json.loads(REFERENCE_PATH.read_text("utf-8"))