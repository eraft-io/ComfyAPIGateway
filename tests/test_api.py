"""End-to-end API tests against a fake ComfyUI client (no real generation)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.api as api
from app.config import Settings

OBJECT_INFO = json.loads(
    (Path(__file__).parent / "fixtures" / "object_info.json").read_text("utf-8")
)


class FakeClient:
    """Stub ComfyUIClient: instant success with one video output."""

    def __init__(self, base_url: str, client_id: str, timeout: float = 30.0) -> None:
        self.base_url = base_url
        self.client_id = client_id
        self.queued: list[dict] = []

    async def aclose(self) -> None:
        pass

    async def object_info(self) -> dict:
        return OBJECT_INFO

    async def system_stats(self) -> dict:
        return {"system": {}}

    async def queue_prompt(self, prompt, extra_data=None, workflow_metadata=None) -> dict:
        self.queued.append(prompt)
        return {"prompt_id": "fake-pid", "number": 1, "node_errors": {}}

    async def history(self, prompt_id: str) -> dict:
        return {
            prompt_id: {
                "status": {"status_str": "success"},
                "outputs": {
                    "92": {
                        "images": [
                            {
                                "filename": "MiniMax_H3_00001_.mp4",
                                "subfolder": "video",
                                "type": "output",
                                "metadata": {"kind": "video"},
                            }
                        ]
                    }
                },
            }
        }

    async def queue(self) -> dict:
        return {"queue_running": [], "queue_pending": []}

    async def view(self, filename, subfolder, kind) -> bytes:
        return b"fake-video-bytes"

    async def upload_image(self, data, filename, overwrite=True, subfolder="") -> dict:
        self.uploaded = (filename, data)
        return {"name": filename, "subfolder": subfolder, "type": "input"}

    @staticmethod
    def image_value(upload) -> str:
        name = upload["name"]
        sub = upload.get("subfolder") or ""
        return f"{sub}/{name}" if sub else name

    async def interrupt(self) -> None:
        pass

    async def userdata(self, path: str) -> bytes:
        return b"{}"

    def ws_url(self) -> str:
        return "ws://fake/ws"

    async def listen(self):
        await asyncio.sleep(3600)
        yield {}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ComfyUIClient", FakeClient)
    settings = Settings(
        workflow_source="file",
        data_dir=tmp_path,
        poll_interval_seconds=0.05,
        job_timeout_seconds=10,
    )
    application = api.create_app(settings)
    with TestClient(application) as test_client:
        yield test_client


def _wait_completed(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "timeout"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job}")


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["comfyui"] == "ok"


def test_describe_workflow(client):
    body = client.get("/v1/workflow").json()
    assert body["node_count"] == 23
    assert "prompt" in body["inputs"]
    assert "16:9 (Widescreen)" in body["options"]["aspect_ratio"]


def test_submit_and_complete(client):
    resp = client.post("/v1/videos", json={"prompt": "a cat", "duration": 5, "seed": 1})
    assert resp.status_code == 202
    job = resp.json()
    assert job["prompt_id"] == "fake-pid"
    finished = _wait_completed(client, job["id"])
    assert finished["status"] == "completed"
    assert finished["progress"] == 1.0
    assert finished["applied"] == {"prompt": "a cat", "duration": 5, "seed": 1}
    assert len(finished["outputs"]) == 1
    out = finished["outputs"][0]
    assert out["filename"] == "MiniMax_H3_00001_.mp4"
    assert out["size"] == len(b"fake-video-bytes")
    # download the artifact
    dl = client.get(f"/v1/jobs/{job['id']}/outputs/{out['filename']}")
    assert dl.status_code == 200
    assert dl.content == b"fake-video-bytes"


def test_unknown_field_rejected(client):
    resp = client.post("/v1/videos", json={"bogus": 1})
    assert resp.status_code == 422


def test_job_not_found(client):
    assert client.get("/v1/jobs/missing").status_code == 404


def test_api_key_enforced(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "ComfyUIClient", FakeClient)
    settings = Settings(
        workflow_source="file",
        data_dir=tmp_path,
        api_keys=("secret",),
        poll_interval_seconds=0.05,
    )
    application = api.create_app(settings)
    with TestClient(application) as test_client:
        assert test_client.get("/v1/workflow").status_code == 401
        ok = test_client.get("/v1/workflow", headers={"X-API-Key": "secret"})
        assert ok.status_code == 200
        # health stays public
        assert test_client.get("/health").status_code == 200


# -- i2v API ----------------------------------------------------------------
def _tiny_png() -> bytes:
    import struct
    import zlib

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    w = h = 8
    raw = b"".join(b"\x00" + bytes((255, 0, 0)) * w for _ in range(h))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def test_list_workflows(client):
    assert client.get("/v1/workflows").json()["workflows"] == ["i2v", "t2v"]


def test_describe_i2v(client):
    body = client.get("/v1/workflow", params={"name": "i2v"}).json()
    assert body["name"] == "i2v"
    assert body["node_count"] == 24
    assert "image" in body["inputs"]


def test_i2v_multipart(client):
    resp = client.post(
        "/v1/images-to-video",
        files={"image": ("ref.png", _tiny_png(), "image/png")},
        data={"prompt": "a cat", "duration": "2"},
    )
    assert resp.status_code == 202, resp.text
    job = resp.json()
    assert job["workflow"] == "i2v"
    assert job["params"]["image"] == "ref.png"
    finished = _wait_completed(client, job["id"])
    assert finished["status"] == "completed"
    assert finished["applied"]["image"] == "ref.png"


def test_i2v_json_base64(client):
    import base64

    b64 = base64.b64encode(_tiny_png()).decode()
    resp = client.post(
        "/v1/videos",
        json={"workflow": "i2v", "image_base64": b64, "prompt": "a cat"},
    )
    assert resp.status_code == 202, resp.text
    job = resp.json()
    assert job["workflow"] == "i2v"
    assert job["params"]["image"] == "input.png"


def test_i2v_requires_image_binding_on_t2v(client):
    # passing an image to the t2v workflow has no LoadImage node -> 400
    resp = client.post("/v1/videos", json={"workflow": "t2v", "image": "ref.png"})
    assert resp.status_code == 400


def test_unknown_workflow(client):
    resp = client.post("/v1/videos", json={"workflow": "nope", "prompt": "x"})
    assert resp.status_code == 502