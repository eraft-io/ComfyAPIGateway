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
    # prompt_id is assigned by the background gated executor, not at submit time
    assert job["status"] == "queued"
    finished = _wait_completed(client, job["id"])
    assert finished["status"] == "completed"
    assert finished["prompt_id"] == "fake-pid"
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


# -- poem video app ---------------------------------------------------------
class FakePoemManager:
    """Instant-completion poem orchestrator backed by the real store."""

    def __init__(self, services) -> None:
        self.store = services.store
        self.settings = services.settings

    async def submit(self, poem, title=None, voice=None, style="ink",
                     aspect_ratio="16:9 (Widescreen)", megapixels=0.1,
                     max_scenes=None) -> dict:
        from app.poem import derive_title, scene_prompt, split_poem

        lines = split_poem(poem)
        if not lines:
            raise ValueError("poem is empty")
        config = {"aspect_ratio": aspect_ratio, "megapixels": megapixels,
                  "fps": 24}
        job = self.store.create_poem(
            poem, derive_title(poem, title), voice or "male-warm",
            style, [], "queued", config,
        )
        work = self.settings.poem_outputs_dir / job["id"]
        work.mkdir(parents=True, exist_ok=True)
        # create a fake video file per scene so scene-video download can be tested
        scenes = []
        for i, line in enumerate(lines):
            vid = work / f"s{i}.mp4"
            vid.write_bytes(b"fake-scene-video-" + str(i).encode())
            scenes.append({
                "index": i, "text": line, "prompt": scene_prompt(line, style),
                "status": "done", "video_job_id": None,
                "video_path": str(vid), "duration": 2.0, "error": None,
            })
        final = work / "final.mp4"
        final.write_bytes(b"fake-final-video")
        output = {"filename": "final.mp4", "local_path": str(final),
                  "size": final.stat().st_size, "duration": 4.0,
                  "width": 320, "height": 180}
        self.store.update_poem(job["id"], status="completed", progress=1.0,
                               output=output, scenes=scenes)
        return self.store.get_poem(job["id"])

    async def cancel(self, poem_id):
        job = self.store.get_poem(poem_id)
        if not job:
            return None
        return self.store.update_poem(poem_id, status="cancelled")

    async def delete(self, poem_id):
        if not self.store.get_poem(poem_id):
            return False
        return self.store.delete_poem(poem_id)

    async def regenerate_scene(self, poem_id, scene_index, *, new_prompt=False):
        job = self.store.get_poem(poem_id)
        if not job or scene_index < 0 or scene_index >= len(job["scenes"]):
            return None
        return {"status": "queued", "scene_index": scene_index, "new_prompt": new_prompt}

    async def reset_storyboard(self, poem_id):
        if not self.store.get_poem(poem_id):
            return None
        return {"status": "generating", "started": True}

    async def synthesize_scene_audio(self, poem_id, scene_index):
        job = self.store.get_poem(poem_id)
        if not job or scene_index < 0 or scene_index >= len(job["scenes"]):
            return None
        return {"status": "queued", "scene_index": scene_index, "started": True}

    async def synthesize_all_audio(self, poem_id):
        job = self.store.get_poem(poem_id)
        if not job:
            return None
        targets = [i for i, s in enumerate(job["scenes"])
                   if s["status"] == "done" and s.get("video_path")]
        if not targets:
            return {"status": "empty", "started": False}
        return {"status": "queued", "started": True, "scenes": targets}

    async def reassemble(self, poem_id):
        if not self.store.get_poem(poem_id):
            return None
        return {"status": "queued", "started": True}

    async def set_scene_subtitle(self, poem_id, scene_index, enabled):
        job = self.store.get_poem(poem_id)
        if not job or scene_index < 0 or scene_index >= len(job["scenes"]):
            return None
        return {"status": "queued", "scene_index": scene_index, "started": True}

    async def set_megapixels(self, poem_id, megapixels):
        job = self.store.get_poem(poem_id)
        if not job:
            return False
        self.store.update_poem(
            poem_id, config={**job["config"], "megapixels": megapixels}
        )
        return True

    async def aclose(self) -> None:
        pass


@pytest.fixture()
def poem_client(client):
    services = client.app.state.services
    services.poem_jobs = FakePoemManager(services)
    return client


def test_index_serves_ui(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "古诗词" in resp.text


def test_poem_voices(client):
    body = client.get("/v1/poem-voices").json()
    assert body["default"] == "male-warm"
    assert any(v["value"] == "male-warm" for v in body["voices"])
    assert all("label" in v for v in body["voices"])


def test_poem_submit_and_download(poem_client):
    resp = poem_client.post("/v1/poem-video", json={
        "poem": "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
        "title": "静夜思",
    })
    assert resp.status_code == 202, resp.text
    job = resp.json()
    assert job["status"] == "completed"
    assert len(job["scenes"]) == 2
    got = poem_client.get(f"/v1/poem-jobs/{job['id']}").json()
    assert got["progress"] == 1.0
    assert got["output"]["filename"] == "final.mp4"
    dl = poem_client.get(f"/v1/poem-jobs/{job['id']}/video")
    assert dl.status_code == 200
    assert dl.content == b"fake-final-video"
    assert dl.headers["content-type"] == "video/mp4"


def test_poem_list(poem_client):
    poem_client.post("/v1/poem-video", json={"poem": "白日依山尽，黄河入海流。"})
    body = poem_client.get("/v1/poem-jobs").json()
    assert len(body["jobs"]) >= 1


def test_poem_empty_400(poem_client):
    resp = poem_client.post("/v1/poem-video", json={"poem": "   "})
    assert resp.status_code == 400


def test_poem_unknown_field_rejected(poem_client):
    resp = poem_client.post("/v1/poem-video", json={"poem": "x", "bogus": 1})
    assert resp.status_code == 422


def test_poem_job_not_found(poem_client):
    assert poem_client.get("/v1/poem-jobs/missing").status_code == 404


def test_poem_job_delete(poem_client):
    job = poem_client.post("/v1/poem-video", json={"poem": "白日依山尽。"}).json()
    assert poem_client.delete(f"/v1/poem-jobs/{job['id']}").status_code == 200
    assert poem_client.get(f"/v1/poem-jobs/{job['id']}").status_code == 404
    # deleting a missing job is 404
    assert poem_client.delete(f"/v1/poem-jobs/{job['id']}").status_code == 404


def test_poem_scene_regenerate_full(poem_client):
    job = poem_client.post("/v1/poem-video", json={"poem": "白日依山尽。"}).json()
    resp = poem_client.post(f"/v1/poem-jobs/{job['id']}/scenes/0/regenerate-full")
    assert resp.status_code == 202, resp.text
    assert resp.json()["new_prompt"] is True
    # unknown scene index is 404
    bad = poem_client.post(f"/v1/poem-jobs/{job['id']}/scenes/9/regenerate-full")
    assert bad.status_code == 404


def test_poem_storyboard_reset(poem_client):
    job = poem_client.post("/v1/poem-video", json={"poem": "白日依山尽。"}).json()
    resp = poem_client.post(f"/v1/poem-jobs/{job['id']}/storyboard/reset")
    assert resp.status_code == 202, resp.text
    assert resp.json() == {"status": "generating", "started": True}
    # unknown job is 404
    missing = poem_client.post("/v1/poem-jobs/nope/storyboard/reset")
    assert missing.status_code == 404


def test_poem_scene_audio_synthesis(poem_client):
    job = poem_client.post("/v1/poem-video", json={"poem": "白日依山尽。"}).json()
    resp = poem_client.post(f"/v1/poem-jobs/{job['id']}/scenes/0/audio")
    assert resp.status_code == 202, resp.text
    assert resp.json() == {"status": "queued", "scene_index": 0, "started": True}
    # unknown scene index is 404
    bad = poem_client.post(f"/v1/poem-jobs/{job['id']}/scenes/9/audio")
    assert bad.status_code == 404


def test_poem_all_audio_synthesis(poem_client, tmp_path):
    services = poem_client.app.state.services
    video = tmp_path / "s0.mp4"
    video.write_bytes(b"fake-clip")
    scenes = [{"index": 0, "text": "床前明月光。", "prompt": "p",
               "status": "done", "video_path": str(video)}]
    job = services.store.create_poem("床前明月光。", "t", "v", "free",
                                     scenes, "completed", {})
    resp = poem_client.post(f"/v1/poem-jobs/{job['id']}/audio")
    assert resp.status_code == 202, resp.text
    assert resp.json() == {"status": "queued", "started": True, "scenes": [0]}
    assert poem_client.post("/v1/poem-jobs/missing/audio").status_code == 404
    # no scene has a video yet
    fresh = services.store.create_poem("白日依山尽。", "t", "v", "free",
                                       [], "queued", {})
    assert poem_client.post(f"/v1/poem-jobs/{fresh['id']}/audio").status_code == 409


def test_poem_all_audio_button_waits_for_the_entire_batch():
    """检查前端语法、重复点击和成片拼接期间的轮询。"""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("未安装 Node.js，跳过前端脚本测试")
    html = (Path(__file__).parents[1] / "app" / "static" / "index.html").read_text("utf-8")
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    syntax = subprocess.run([node, "--check"], input=script, text=True,
                            capture_output=True, timeout=10)
    assert syntax.returncode == 0, syntax.stderr
    action = "function synthesizeAllAudio(){" + script.split(
        "function synthesizeAllAudio(){", 1)[1].split("function toggleSceneSubtitle", 1)[0]
    harness = """
const assert = require('node:assert/strict');
let currentJobId = 'job-1';
const btn = { disabled: false, textContent: '' };
const $ = () => btn;
let calls = 0, stillBusy;
function api(url, options){
  assert.equal(url, '/v1/poem-jobs/job-1/audio');
  assert.equal(options.method, 'POST');
  calls++;
  return Promise.resolve();
}
function pollStoryboard(predicate){ stillBusy = predicate; }
function alert(message){ throw new Error(message); }
""" + action + """
synthesizeAllAudio();
synthesizeAllAudio();
assert.equal(calls, 1);
assert.equal(btn.disabled, true);
Promise.resolve().then(() => {
  assert.equal(stillBusy({scenes: [{audio_status: 'generating'}]}), true);
  assert.equal(stillBusy({scenes: [{audio_status: 'done', audio_batch_status: 'assembling'}]}), true);
  assert.equal(stillBusy({scenes: [{audio_status: 'done', audio_batch_status: null}]}), false);
}).catch(error => { console.error(error); process.exitCode = 1; });
"""
    result = subprocess.run([node], input=harness, text=True,
                            capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_poem_scene_subtitle_add_and_remove(poem_client):
    job = poem_client.post("/v1/poem-video", json={"poem": "白日依山尽。"}).json()
    resp = poem_client.post(f"/v1/poem-jobs/{job['id']}/scenes/0/subtitle")
    assert resp.status_code == 202, resp.text
    assert resp.json() == {"status": "queued", "scene_index": 0, "started": True}
    # remove again
    resp = poem_client.delete(f"/v1/poem-jobs/{job['id']}/scenes/0/subtitle")
    assert resp.status_code == 200, resp.text
    # unknown scene index is 404
    assert poem_client.post(f"/v1/poem-jobs/{job['id']}/scenes/9/subtitle").status_code == 404
    assert poem_client.delete(f"/v1/poem-jobs/{job['id']}/scenes/9/subtitle").status_code == 404


def test_poem_scene_video_serves_subtitled_copy(poem_client, tmp_path):
    services = poem_client.app.state.services
    video = tmp_path / "s0.mp4"
    video.write_bytes(b"fake-clip")
    subtitled = tmp_path / "s0.subtitled.mp4"
    subtitled.write_bytes(b"subtitled-clip")
    scenes = [{"index": 0, "text": "床前明月光。", "prompt": "p",
               "status": "done", "video_path": str(video),
               "subtitle_video_path": str(subtitled)}]
    job = services.store.create_poem("床前明月光。", "t", "v", "free",
                                     scenes, "completed", {})
    resp = poem_client.get(f"/v1/poem-jobs/{job['id']}/scenes/0/video")
    assert resp.status_code == 200
    assert resp.content == b"subtitled-clip"
    assert resp.headers["cache-control"] == "no-store"


def test_poem_reassemble(poem_client):
    job = poem_client.post("/v1/poem-video", json={"poem": "白日依山尽。"}).json()
    resp = poem_client.post(f"/v1/poem-jobs/{job['id']}/reassemble")
    assert resp.status_code == 202, resp.text
    assert resp.json() == {"status": "queued", "started": True}
    missing = poem_client.post("/v1/poem-jobs/nope/reassemble")
    assert missing.status_code == 404


def test_poem_clarity_update(poem_client):
    services = poem_client.app.state.services
    job = poem_client.post(
        "/v1/poem-video", json={"poem": "白日依山尽。", "megapixels": 0.1}
    ).json()
    resp = poem_client.patch(
        f"/v1/poem-jobs/{job['id']}/config", json={"megapixels": 0.5}
    )
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"megapixels": 0.5}
    stored = services.store.get_poem(job["id"])["config"]
    assert stored["megapixels"] == 0.5
    assert stored["aspect_ratio"]  # the other settings are preserved
    # below the workflow floor is rejected
    low = poem_client.patch(
        f"/v1/poem-jobs/{job['id']}/config", json={"megapixels": 0.05}
    )
    assert low.status_code == 422
    # unknown job is 404
    missing = poem_client.patch(
        "/v1/poem-jobs/nope/config", json={"megapixels": 0.5}
    )
    assert missing.status_code == 404


def test_poem_video_not_ready(poem_client):
    services = poem_client.app.state.services
    job = services.store.create_poem("床前明月光。", "t", "v", "ink", [], "queued", {})
    resp = poem_client.get(f"/v1/poem-jobs/{job['id']}/video")
    assert resp.status_code == 404


def test_poem_scene_video_download(poem_client):
    resp = poem_client.post("/v1/poem-video", json={
        "poem": "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
    })
    job = resp.json()
    # scene 0
    dl = poem_client.get(f"/v1/poem-jobs/{job['id']}/scenes/0/video")
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "video/mp4"
    # a regenerated clip has the same URL, so it must not be cached
    assert dl.headers["cache-control"] == "no-store"
    assert dl.content == b"fake-scene-video-0"
    # scene 1
    dl = poem_client.get(f"/v1/poem-jobs/{job['id']}/scenes/1/video")
    assert dl.status_code == 200
    assert dl.content == b"fake-scene-video-1"


def test_poem_scene_audio_not_cached(poem_client, tmp_path):
    services = poem_client.app.state.services
    audio = tmp_path / "s0.mp3"
    audio.write_bytes(b"fake-recitation")
    scenes = [{"index": 0, "text": "床前明月光。", "prompt": "p",
               "status": "done", "video_path": None, "audio_path": str(audio)}]
    job = services.store.create_poem("床前明月光。", "t", "v", "free",
                                     scenes, "completed", {})
    resp = poem_client.get(f"/v1/poem-jobs/{job['id']}/scenes/0/audio")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/mpeg"
    # a re-synthesized recitation has the same URL, so it must not be cached
    assert resp.headers["cache-control"] == "no-store"
    assert resp.content == b"fake-recitation"


def test_poem_scene_video_not_found(poem_client):
    resp = poem_client.post("/v1/poem-video", json={"poem": "床前明月光。"})
    job = resp.json()
    # out-of-range index
    assert poem_client.get(
        f"/v1/poem-jobs/{job['id']}/scenes/99/video"
    ).status_code == 404
    # non-existent job
    assert poem_client.get(
        "/v1/poem-jobs/missing/scenes/0/video"
    ).status_code == 404


def test_poem_scene_video_not_ready_yet(poem_client):
    services = poem_client.app.state.services
    scenes = [{"index": 0, "text": "床前明月光。", "prompt": "p",
               "status": "generating", "video_path": None}]
    job = services.store.create_poem("床前明月光。", "t", "v", "ink",
                                     scenes, "running", {})
    resp = poem_client.get(f"/v1/poem-jobs/{job['id']}/scenes/0/video")
    assert resp.status_code == 404