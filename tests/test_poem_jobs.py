"""Orchestrator tests with fake JobManager / media (no network, no ffmpeg).

Verifies scene ordering, progress advance, H3 native-recitation prompts,
character-based durations, failure retry and terminal states.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.config import Settings
from app.media import MediaError
from app.poem import estimate_duration
from app.poem_jobs import PoemJobManager
from app.store import JobStore

POEM = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"


class FakeMedia:
    """Records calls and fabricates output files / durations."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        self.durations: dict[str, float] = {}

    async def probe_duration(self, path) -> float:
        self.calls.append(("probe_duration", str(path)))
        return self.durations.get(str(path), 2.0)

    async def probe_video_spec(self, path):
        self.calls.append(("probe_video_spec", str(path)))
        return (320, 180, 24)

    async def has_audio(self, path) -> bool:
        return True

    async def concat_videos(self, paths, out, w, h, fps) -> None:
        self.calls.append(("concat_videos", [str(p) for p in paths], str(out)))
        Path(out).write_bytes(b"concat")
        self.durations[str(out)] = sum(self.durations.get(str(p), 2.0) for p in paths)


class FakeJobManager:
    """Creates real store jobs and instantly resolves them (success or failure)."""

    def __init__(self, store: JobStore, media: FakeMedia, settings: Settings,
                 fail_count: int = 0, submit_error_count: int = 0) -> None:
        self.store = store
        self.media = media
        self.settings = settings
        self.fail_count = fail_count
        self.submit_error_count = submit_error_count
        self.submitted: list[dict] = []

    async def submit(self, params, webhook_url=None, workflow="t2v", **kw) -> dict:
        self.submitted.append(dict(params))
        if self.submit_error_count > 0:
            self.submit_error_count -= 1
            from app.workflow import WorkflowError

            raise WorkflowError("ComfyUI rejected the prompt: transient")
        job = self.store.create(params, params, "fake-pid", "queued", None, workflow)
        if self.fail_count > 0:
            self.fail_count -= 1
            self.store.update(job["id"], status="failed", error="boom")
            return job
        # fabricate a scene video whose actual duration matches the request
        job_dir = self.settings.outputs_dir / job["id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        video = job_dir / "scene.mp4"
        video.write_bytes(b"video")
        actual = float(params["duration"])
        self.media.durations[str(video)] = actual
        outputs = [{"filename": "scene.mp4", "local_path": str(video), "size": 5}]
        self.store.update(job["id"], status="completed", progress=1.0, outputs=outputs)
        return job


def _make(tmp_path, *, fail_count=0, submit_error_count=0,
          llm_fn=None, qwen_api_key=""):
    settings = Settings(
        data_dir=tmp_path,
        poll_interval_seconds=0.01,
        job_timeout_seconds=5,
        qwen_api_key=qwen_api_key,
    )
    store = JobStore(settings.db_path)
    media = FakeMedia()
    jobs = FakeJobManager(store, media, settings, fail_count=fail_count,
                          submit_error_count=submit_error_count)
    mgr = PoemJobManager(settings, jobs, store, media, llm_fn=llm_fn)
    return mgr, store, media, jobs, settings


def _run(coro):
    return asyncio.run(coro)


def test_success_ordering_and_sync(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM, title="静夜思")
        task = mgr._tasks[job["id"]]
        await task
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert final["progress"] == 1.0
    assert final["title"] == "静夜思"
    assert len(final["scenes"]) == 2
    assert all(s["status"] == "done" for s in final["scenes"])
    # two scenes -> two t2v submissions, in order
    assert len(jobs.submitted) == 2
    assert all(p["turbo_mode"] is True for p in jobs.submitted)
    # each prompt carries an Audio directive reciting its own line
    for p, scene in zip(jobs.submitted, final["scenes"]):
        assert "Audio:" in p["prompt"]
        assert scene["text"] in p["prompt"]
        assert p["prompt"].startswith(scene["prompt"])
    # duration sized from character count: 10 spoken chars -> ceil(10/3 + 1) = 5s
    assert [p["duration"] for p in jobs.submitted] == [
        estimate_duration(s["text"]) for s in final["scenes"]
    ]
    assert [p["duration"] for p in jobs.submitted] == [5, 5]
    # output artifact recorded
    out = final["output"]
    assert out["filename"] == "final.mp4"
    assert Path(out["local_path"]).is_file()
    assert (out["width"], out["height"]) == (320, 180)
    # each clip already carries its H3 recitation audio, so assembly is a single
    # concat_videos in scene order -- no external TTS / padding / mixing.
    kinds = [c[0] for c in media.calls]
    assert kinds.count("concat_videos") == 1
    assert "pad_audio" not in kinds
    assert "concat_audio" not in kinds
    assert "mix" not in kinds
    concat = next(c for c in media.calls if c[0] == "concat_videos")
    assert concat[1] == [s["video_path"] for s in final["scenes"]]
    store.close()


def test_progress_advances_per_scene(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)
    seen: list[float] = []

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        task = mgr._tasks[pid]
        while not task.done():
            seen.append(store.get_poem(pid)["progress"])
            await asyncio.sleep(0.005)
        await task
        return store.get_poem(pid)

    final = _run(run())
    assert final["status"] == "completed"
    # progress is monotonic and reaches 1.0
    assert seen == sorted(seen)
    assert final["progress"] == 1.0
    store.close()


def test_retry_on_generation_failure(tmp_path):
    # first submission fails, retry (lower megapixels) succeeds
    mgr, store, media, jobs, settings = _make(tmp_path, fail_count=1)

    async def run():
        job = await mgr.submit("床前明月光。", megapixels=0.5)  # single scene
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert len(jobs.submitted) == 2
    # retry reduces megapixels but stays >= the 0.1 MP node floor
    assert jobs.submitted[1]["megapixels"] < jobs.submitted[0]["megapixels"]
    assert jobs.submitted[1]["megapixels"] >= 0.1
    store.close()


def test_retry_clamps_megapixels_floor(tmp_path):
    # starting at the 0.1 MP minimum, retry must not drop below it
    mgr, store, media, jobs, settings = _make(tmp_path, fail_count=1)

    async def run():
        job = await mgr.submit("床前明月光。", megapixels=0.1)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert len(jobs.submitted) == 2
    assert all(p["megapixels"] >= 0.1 for p in jobs.submitted)
    store.close()


def test_retry_on_submit_exception(tmp_path):
    # submit itself raises (e.g. transient upstream rejection) -> retry succeeds
    mgr, store, media, jobs, settings = _make(tmp_path, submit_error_count=1)

    async def run():
        job = await mgr.submit("床前明月光。")
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert len(jobs.submitted) == 2
    store.close()


def test_generation_failure_terminal(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path, fail_count=99)

    async def run():
        job = await mgr.submit("床前明月光，疑是地上霜。")
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "failed"
    assert "generation failed" in final["error"]
    assert final["output"] is None
    # exactly two attempts for the single scene
    assert len(jobs.submitted) == 2
    store.close()


def test_empty_poem_rejected(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        with pytest.raises(ValueError):
            await mgr.submit("   ")

    _run(run())
    store.close()


# -- Qwen storyboard --------------------------------------------------------
def test_llm_storyboard_rebuilds_scenes(tmp_path, caplog):
    import logging

    from app.llm import Shot

    calls: list[dict] = []

    async def fake_llm(poem, *, api_key, base_url, model, max_shots):
        calls.append({"poem": poem, "model": model, "max_shots": max_shots})
        # Qwen decides a 3-shot storyboard covering the whole poem
        return [
            Shot(text="床前明月光，", prompt="月光如水洒落床前，冷色调", style="水墨"),
            Shot(text="疑是地上霜。", prompt="地面清冷似霜，特写", style="水墨"),
            Shot(text="举头望明月，低头思故乡。", prompt="举头望远月，思乡氛围", style="写意"),
        ]

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=fake_llm, qwen_api_key="k"
    )

    async def run():
        job = await mgr.submit(POEM, title="静夜思")
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    with caplog.at_level(logging.INFO, logger="app.poem_jobs"):
        final = _run(run())
    assert final["status"] == "completed"
    # each Qwen shot is logged with its style, text and full prompt
    logged = caplog.text
    assert logged.count("Qwen shot ") == 3
    assert "Qwen shot 1/3 [style=水墨]" in logged
    assert "月光如水洒落床前，冷色调" in logged
    assert "举头望远月，思乡氛围" in logged
    # scenes rebuilt from the 3 shots (not the 2 template lines)
    assert len(final["scenes"]) == 3
    assert [s["text"] for s in final["scenes"]] == [
        "床前明月光，", "疑是地上霜。", "举头望明月，低头思故乡。"
    ]
    assert final["scenes"][2]["style"] == "写意"
    # the LLM prompts drive generation, each extended with an Audio recitation
    for p, scene in zip(jobs.submitted, final["scenes"]):
        assert p["prompt"].startswith(scene["prompt"])
        assert "Audio:" in p["prompt"]
        assert scene["text"] in p["prompt"]
    assert "月光如水" in jobs.submitted[0]["prompt"]
    assert calls[0]["max_shots"] == settings.poem_max_scenes
    store.close()


def test_llm_failure_falls_back_to_template(tmp_path):
    async def boom(poem, **kwargs):
        raise RuntimeError("qwen down")

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=boom, qwen_api_key="k"
    )

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    # template split (2 scenes) with style-free prompts (no ink-wash imposed)
    assert len(final["scenes"]) == 2
    assert all("水墨" not in s["prompt"] for s in final["scenes"])
    assert all("床前明月光" in s["prompt"] or "举头望明月" in s["prompt"]
               for s in final["scenes"])
    store.close()


def test_llm_skipped_without_api_key(tmp_path):
    invoked = {"n": 0}

    async def fake_llm(poem, **kwargs):
        invoked["n"] += 1
        return []

    # no qwen_api_key -> interpretation skipped entirely
    mgr, store, media, jobs, settings = _make(tmp_path, llm_fn=fake_llm)

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert invoked["n"] == 0
    assert len(final["scenes"]) == 2  # template fallback
    store.close()