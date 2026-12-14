"""Orchestrator tests with fake JobManager / media (no network, no ffmpeg).

Verifies scene ordering, progress advance, H3 native-recitation prompts,
character-based durations, failure retry and terminal states.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path

import pytest

from app.config import Settings
from app.media import MediaError
from app.poem import estimate_duration, split_poem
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

    async def concat_audio(self, paths, out) -> None:
        self.calls.append(("concat_audio", [str(p) for p in paths], str(out)))
        Path(out).write_bytes(b"audio")

    async def fit_audio(self, src, target_dur, out) -> float:
        """Aligns a recitation with its video; returns the tempo applied."""
        self.calls.append(("fit_audio", str(src), target_dur, str(out)))
        Path(out).write_bytes(b"aligned")
        return 1.0

    async def mix(self, video, voice, out, ambient_vol=0.0) -> None:
        self.calls.append(("mix", str(video), str(voice), str(out)))
        Path(out).write_bytes(b"mixed")
        self.durations[str(out)] = self.durations.get(str(video), 2.0)

    async def burn_subtitle(self, video, text, out, font_file=None) -> str:
        self.calls.append(("burn_subtitle", str(video), text, str(out), font_file))
        Path(out).write_bytes(b"subtitled")
        self.durations[str(out)] = self.durations.get(str(video), 2.0)
        return str(out)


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


async def _default_llm(scene_text, **kwargs):
    return f"提示词：{scene_text}"


async def _default_segment(poem, *, max_segments=8, **kwargs):
    """Same cut the app submits with: tests only care about the pipeline."""
    return split_poem(poem, max_segments)


async def _default_recite(poem, scene_texts, **kwargs):
    """A recitation plan that names each scene, so tests can follow it to TTS."""
    from app.llm import Recitation

    return [
        Recitation(f"用普通话朗诵第{i + 1}镜。", "sad" if i else "")
        for i in range(len(scene_texts))
    ]


def _make(tmp_path, *, fail_count=0, submit_error_count=0,
          llm_fn=None, segment_fn=_default_segment, recite_fn=_default_recite,
          qwen_api_key="k", poem_use_llm=True):
    if llm_fn is None:
        llm_fn = _default_llm
    settings = Settings(
        data_dir=tmp_path,
        poll_interval_seconds=0.01,
        job_timeout_seconds=5,
        qwen_api_key=qwen_api_key,
        poem_use_llm=poem_use_llm,
    )
    store = JobStore(settings.db_path)
    media = FakeMedia()
    jobs = FakeJobManager(store, media, settings, fail_count=fail_count,
                          submit_error_count=submit_error_count)
    mgr = PoemJobManager(settings, jobs, store, media, llm_fn=llm_fn,
                         segment_fn=segment_fn, recite_fn=recite_fn)
    return mgr, store, media, jobs, settings


def _run(coro):
    return asyncio.run(coro)


@pytest.fixture(autouse=True)
def _no_recitation(monkeypatch):
    """Tests never call Bailian: the recitation is "unavailable" unless a test
    installs its own fake synthesize."""
    from app import poem_jobs, tts

    async def unavailable(*args, **kwargs):
        raise tts.TTSError("recitation unavailable in tests")

    monkeypatch.setattr(poem_jobs.tts, "synthesize", unavailable)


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
    # each prompt is the visual scene prompt only (no Audio directive)
    for p, scene in zip(jobs.submitted, final["scenes"]):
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
    # assembly: concat_videos for video-only clips; no concat_audio/mix when
    # TTS is unavailable (the recitation is stubbed out in tests).
    kinds = [c[0] for c in media.calls]
    assert kinds.count("concat_videos") == 1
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
    # the scene records the clarity of the attempt that succeeded (the retry)
    assert final["scenes"][0]["megapixels"] == jobs.submitted[1]["megapixels"]
    assert final["scenes"][0]["resolution"] == [320, 180]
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


# -- Qwen per-scene prompt generation -----------------------------------------
def test_llm_generates_prompts_per_scene(tmp_path, caplog):
    import logging

    calls: list[dict] = []

    async def fake_llm(scene_text, *, api_key, base_url, model):
        calls.append({"text": scene_text, "model": model})
        return f"AI分镜提示词：{scene_text}"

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
    # scene split is kept (2 template lines); the model is called once per
    # scene's verse, in scene order
    texts = [s["text"] for s in final["scenes"]]
    assert len(texts) == 2
    assert [c["text"] for c in calls] == texts
    # each scene's prompt was rewritten by the model for that verse only
    assert [s["prompt"] for s in final["scenes"]] == [
        f"AI分镜提示词：{t}" for t in texts
    ]
    assert all(s["style"] == "3D现代动画" for s in final["scenes"])
    # the AI prompts drive generation
    for p, scene in zip(jobs.submitted, final["scenes"]):
        assert p["prompt"] == scene["prompt"]
    assert calls[0]["model"] == settings.qwen_model
    store.close()


# -- semantic segmentation of the whole poem ----------------------------------
def test_semantic_segmentation_recuts_the_poem(tmp_path):
    """Qwen reads the whole poem and re-cuts it before scene 1 is generated."""
    seen: list[tuple[str, int]] = []
    cut = ["床前明月光，疑是地上霜。举头望明月，", "低头思故乡。"]

    async def segment(poem, *, max_segments, **kwargs):
        seen.append((poem, max_segments))
        return cut

    mgr, store, media, jobs, settings = _make(tmp_path, segment_fn=segment)

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert seen == [(POEM, 8)]  # the whole poem, once, with the scene cap
    assert final["status"] == "completed"
    assert [s["text"] for s in final["scenes"]] == cut
    assert final["config"]["segmented"] is True
    # the re-cut drives prompts and videos, in order
    assert len(jobs.submitted) == 2
    assert [s["prompt"] for s in final["scenes"]] == [
        f"提示词：{text}" for text in cut
    ]
    store.close()


def test_segmentation_runs_before_first_video(tmp_path):
    """No video is submitted with the placeholder punctuation split."""
    order: list[str] = []

    async def segment(poem, **kwargs):
        order.append("segment")
        return [poem]

    async def llm_fn(scene_text, **kwargs):
        order.append(f"prompt:{scene_text}")
        return f"提示词：{scene_text}"

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=llm_fn, segment_fn=segment
    )

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    # one whole-poem scene: the placeholder 2-line split never reached a video
    assert order == ["segment", f"prompt:{POEM}"]
    assert len(final["scenes"]) == 1
    assert len(jobs.submitted) == 1
    assert jobs.submitted[0]["duration"] == estimate_duration(POEM)
    store.close()


def test_auto_scene_count_grows_for_a_long_poem(tmp_path):
    """"auto" is not a fixed 8: a long poem gets as many scenes as it needs."""
    poem = "床前明月光，疑是地上霜。" * 78  # 780 spoken chars
    seen: dict[str, int] = {}

    async def segment(text, *, max_segments, **kwargs):
        seen["limit"] = max_segments
        return split_poem(text, max_segments)

    mgr, store, media, jobs, settings = _make(tmp_path, segment_fn=segment)

    async def run():
        job = await mgr.submit(poem)  # no max_scenes -> auto
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    # 780 chars need at least 29 scenes to keep every scene inside one clip
    assert seen["limit"] == 29
    assert final["config"]["max_scenes"] == 29
    assert len(final["scenes"]) == 29
    assert final["status"] == "completed"
    store.close()


def test_segmentation_failure_keeps_punctuation_split(tmp_path):
    """A failed segmentation falls back to the placeholder split, not a failed job."""

    async def segment(poem, **kwargs):
        raise RuntimeError("qwen down")

    mgr, store, media, jobs, settings = _make(tmp_path, segment_fn=segment)

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert [s["text"] for s in final["scenes"]] == split_poem(POEM)
    assert final["config"]["segmented"] is False
    store.close()


def test_resume_does_not_recut_the_poem(tmp_path):
    """A resumed job keeps the cut its scenes were generated from."""
    calls: list[str] = []

    async def segment(poem, **kwargs):
        calls.append(poem)
        return ["床前明月光，", "疑是地上霜。举头望明月，低头思故乡。"]

    mgr, store, media, jobs, settings = _make(tmp_path, segment_fn=segment)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        cut = [s["text"] for s in store.get_poem(pid)["scenes"]]
        # as after an interruption the page resumes from
        store.update_poem(pid, status="failed")
        jobs.submitted.clear()
        await mgr._run(pid)
        return cut, store.get_poem(pid)

    cut, final = _run(run())
    assert calls == [POEM]  # segmentation ran once, on the first run
    assert [s["text"] for s in final["scenes"]] == cut
    assert final["status"] == "completed"
    store.close()


def test_regenerate_scene_with_new_prompt(tmp_path):
    calls: list[str] = []
    counter = {"n": 0}

    async def fake_llm(scene_text, **kwargs):
        counter["n"] += 1
        calls.append(scene_text)
        return f"提示词v{counter['n']}：{scene_text}"

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=fake_llm, qwen_api_key="k"
    )

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        first = store.get_poem(pid)
        scene1_video = first["scenes"][0]["video_path"]
        submitted_before = len(jobs.submitted)
        result = await mgr.regenerate_scene(pid, 1, new_prompt=True)
        assert result["status"] == "queued"
        await mgr._tasks[pid]
        return first, store.get_poem(pid), scene1_video, submitted_before

    first, final, scene1_video, submitted_before = _run(run())
    assert final["status"] == "completed"
    # scene 1 untouched; scene 2 got a freshly rewritten prompt + new video
    assert final["scenes"][0]["video_path"] == scene1_video
    assert len(jobs.submitted) == submitted_before + 1
    assert calls[-1] == final["scenes"][1]["text"]
    new_prompt = final["scenes"][1]["prompt"]
    assert new_prompt != first["scenes"][1]["prompt"]
    assert jobs.submitted[-1]["prompt"] == new_prompt
    store.close()


def test_delete_removes_job_and_artifacts(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit("床前明月光。")
        await mgr._tasks[job["id"]]
        out_dir = settings.poem_outputs_dir / job["id"]
        assert out_dir.is_dir()
        assert await mgr.delete(job["id"]) is True
        assert store.get_poem(job["id"]) is None
        assert not out_dir.exists()
        # deleting again reports the missing job
        assert await mgr.delete(job["id"]) is False

    _run(run())
    store.close()


def test_llm_prompt_persisted_immediately_per_scene(tmp_path):
    """Each generated prompt is persisted before the next scene is interpreted,
    so the frontend can display prompts one by one while Qwen is still running.
    """
    second_started = asyncio.Event()
    release = asyncio.Event()

    async def slow_llm(scene_text, **kwargs):
        if "举头" in scene_text:
            second_started.set()
            await release.wait()
        return f"AI提示词：{scene_text}"

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=slow_llm, qwen_api_key="k"
    )

    async def run():
        job = await mgr.submit(POEM)
        task = mgr._tasks[job["id"]]
        await asyncio.wait_for(second_started.wait(), timeout=10)
        # first scene's AI prompt is already visible while scene 2 is pending
        mid = store.get_poem(job["id"])
        release.set()
        await task
        return mid, store.get_poem(job["id"])

    mid, final = _run(run())
    assert mid["storyboard_status"] == "generating"
    assert mid["scenes"][0]["prompt"] == f"AI提示词：{mid['scenes'][0]['text']}"
    assert "style" in mid["scenes"][0]
    # scene 2 has not been interpreted yet: still the template prompt
    assert "style" not in mid["scenes"][1]
    assert final["status"] == "completed"
    assert all("style" in s for s in final["scenes"])
    store.close()


def test_video_generation_pipelined_with_prompt_generation(tmp_path):
    """A scene's video starts generating as soon as its prompt is ready,
    without waiting for the remaining scenes' prompts."""
    second_prompt_started = asyncio.Event()
    release_prompts = asyncio.Event()

    async def slow_llm(scene_text, **kwargs):
        if "举头" in scene_text:
            second_prompt_started.set()
            await release_prompts.wait()
        return f"AI提示词：{scene_text}"

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=slow_llm, qwen_api_key="k"
    )

    async def run():
        job = await mgr.submit(POEM)
        task = mgr._tasks[job["id"]]
        await asyncio.wait_for(second_prompt_started.wait(), timeout=10)
        # scene 1's video was already generated while the model is still
        # writing scene 2's prompt
        assert len(jobs.submitted) == 1
        assert jobs.submitted[0]["prompt"] == f"AI提示词：{job['scenes'][0]['text']}"
        release_prompts.set()
        await task
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert len(jobs.submitted) == 2
    store.close()


def test_llm_partial_failure_fails_job(tmp_path):
    """One scene's prompt failing aborts the job before its video starts."""
    async def flaky_llm(scene_text, **kwargs):
        if "举头" in scene_text:
            raise RuntimeError("qwen down")
        return f"AI提示词：{scene_text}"

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=flaky_llm, qwen_api_key="k"
    )

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "failed"
    assert "scene 2 prompt generation failed" in final["error"]
    # scene 1 (valid prompt) got its video; scene 2 never started with a template
    assert len(jobs.submitted) == 1
    assert "AI提示词" in jobs.submitted[0]["prompt"]
    store.close()


def test_llm_failure_fails_job(tmp_path):
    """Prompt generation failure is fatal: no template-prompt fallback."""
    async def boom(scene_text, **kwargs):
        raise RuntimeError("qwen down")

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=boom, qwen_api_key="k"
    )

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "failed"
    assert "prompt generation failed" in final["error"]
    assert final["storyboard_status"] == "failed"
    # no video was ever generated from a fallback template prompt
    assert jobs.submitted == []
    store.close()


def test_missing_api_key_fails_job(tmp_path):
    invoked = {"n": 0}

    async def fake_llm(scene_text, **kwargs):
        invoked["n"] += 1
        return ""

    # LLM enabled but no key: the job fails loudly instead of using templates
    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=fake_llm, qwen_api_key=""
    )

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "failed"
    assert "DASHSCOPE_API_KEY" in final["error"]
    assert invoked["n"] == 0
    assert jobs.submitted == []
    store.close()


def test_llm_disabled_uses_template_prompts(tmp_path):
    # explicitly opting out (POEM_USE_LLM=false) still allows template prompts
    invoked = {"n": 0}
    segmented = {"n": 0}

    async def fake_llm(scene_text, **kwargs):
        invoked["n"] += 1
        return ""

    async def fake_segment(poem, **kwargs):
        segmented["n"] += 1
        return split_poem(poem)

    mgr, store, media, jobs, settings = _make(
        tmp_path, llm_fn=fake_llm, segment_fn=fake_segment,
        qwen_api_key="", poem_use_llm=False,
    )

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert invoked["n"] == 0
    assert segmented["n"] == 0  # no model call at all without the LLM
    assert len(final["scenes"]) == 2  # template fallback
    store.close()


def test_resume_skips_finished_and_reuses_written_prompts(tmp_path):
    """Resuming an interrupted pipeline: scenes with a video are skipped,
    prompts Qwen already wrote are reused, the rest get freshly generated
    prompts (never template prompts)."""
    calls: list[str] = []

    async def fake_llm(scene_text, **kwargs):
        calls.append(scene_text)
        return f"AI提示词：{scene_text}"

    mgr, store, media, jobs, settings = _make(tmp_path, llm_fn=fake_llm)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        # simulate an interrupted pipeline run
        scenes = store.get_poem(pid)["scenes"]
        scenes[0].update(status="done", video_path="old0.mp4",
                         audio_path="s0.mp3", duration=8.0)
        scenes[1].update(status="pending", video_path=None, audio_path=None,
                         duration=None, prompt="AI提示词：已写好的", style="3D现代动画")
        third = dict(scenes[1], index=2, text="第三镜诗句", prompt="模板提示词")
        third.pop("style")
        scenes.append(third)
        store.update_poem(pid, scenes=scenes, status="failed")
        jobs.submitted.clear()
        calls.clear()
        await mgr._run(pid)
        return store.get_poem(pid)

    final = _run(run())
    assert final["status"] == "completed"
    # only the scene without an AI prompt went back to the model
    assert calls == ["第三镜诗句"]
    # scene 0 kept its video; scenes 1 and 2 were generated in order
    assert [p["prompt"] for p in jobs.submitted] == [
        "AI提示词：已写好的", "AI提示词：第三镜诗句"
    ]
    assert final["scenes"][0]["video_path"] == "old0.mp4"
    assert final["storyboard_status"] == "done"
    store.close()


def test_reset_storyboard_generates_only_missing_prompts(tmp_path):
    """Reset puts the storyboard back to generating and lets Qwen write the
    prompts that are missing; existing prompts/videos are kept, no video
    is generated."""
    calls: list[str] = []

    async def fake_llm(scene_text, **kwargs):
        calls.append(scene_text)
        return f"AI提示词：{scene_text}"

    mgr, store, media, jobs, settings = _make(tmp_path, llm_fn=fake_llm)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        # simulate an interrupted pipeline run (storyboard marked done)
        scenes = store.get_poem(pid)["scenes"]
        scenes[0].update(status="done", video_path="old0.mp4",
                         audio_path="s0.mp3", duration=8.0)
        scenes[1].update(status="generating", video_path=None, audio_path=None,
                         duration=None, prompt="模板提示词")
        scenes[1].pop("style", None)
        scenes.append(dict(scenes[1], index=2, text="第三镜诗句"))
        store.update_poem(pid, scenes=scenes, status="cancelled",
                          storyboard_status="done")
        jobs.submitted.clear()
        calls.clear()
        result = await mgr.reset_storyboard(pid)
        assert result == {"status": "generating", "started": True}
        # the frontend sees the generating state immediately
        mid = store.get_poem(pid)
        assert mid["storyboard_status"] == "generating"
        assert mid["scenes"][1]["status"] == "pending"
        await mgr._tasks[f"{pid}_sb"]
        return store.get_poem(pid)

    final = _run(run())
    assert final["storyboard_status"] == "done"
    # the job itself is untouched: no video was generated
    assert final["status"] == "cancelled"
    assert jobs.submitted == []
    assert calls == [final["scenes"][1]["text"], "第三镜诗句"]
    assert final["scenes"][0]["video_path"] == "old0.mp4"
    assert final["scenes"][2]["prompt"] == "AI提示词：第三镜诗句"
    store.close()


def test_reset_storyboard_rejected_while_running(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        blocker = asyncio.create_task(asyncio.sleep(10))
        mgr._tasks[pid] = blocker
        try:
            return await mgr.reset_storyboard(pid)
        finally:
            blocker.cancel()
            await asyncio.gather(blocker, return_exceptions=True)
            mgr._tasks.pop(pid, None)

    assert _run(run()) == {"status": "running", "started": False}
    store.close()


def test_set_scene_subtitle_adds_and_removes(tmp_path):
    """Adding a subtitle leaves the original clip untouched and re-assembles."""
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        original_clip = store.get_poem(pid)["scenes"][0]["video_path"]
        jobs.submitted.clear()
        media.calls.clear()
        # add
        assert await mgr.set_scene_subtitle(pid, 0, True) == {
            "status": "queued", "scene_index": 0, "started": True}
        assert store.get_poem(pid)["scenes"][0]["subtitle_status"] == "generating"
        await mgr._tasks[f"{pid}_subtitle"]
        # remove
        await mgr.set_scene_subtitle(pid, 0, False)
        await mgr._tasks[f"{pid}_subtitle"]
        return store.get_poem(pid), original_clip

    final, original = _run(run())
    # the subtitle was burned into a separate copy; the original clip is unchanged
    assert final["scenes"][0]["subtitle_video_path"] is None
    assert final["scenes"][0]["video_path"] == original
    assert any(c[0] == "burn_subtitle" for c in media.calls)
    # the final film was re-assembled (add, then remove)
    assert jobs.submitted == []
    assert any(c[0] == "concat_videos" for c in media.calls)
    store.close()


def test_set_scene_subtitle_failure_is_reported(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def broken_burn(*args, **kwargs):
        raise RuntimeError("ffmpeg crashed")

    media.burn_subtitle = broken_burn

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        await mgr.set_scene_subtitle(pid, 0, True)
        await mgr._tasks[f"{pid}_subtitle"]
        return store.get_poem(pid)

    final = _run(run())
    scene = final["scenes"][0]
    assert scene["subtitle_status"] == "failed"
    assert "ffmpeg crashed" in scene["subtitle_error"]
    assert scene["subtitle_video_path"] is None
    store.close()


def test_set_scene_subtitle_rejected_while_running(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        blocker = asyncio.create_task(asyncio.sleep(10))
        mgr._tasks[pid] = blocker
        try:
            return await mgr.set_scene_subtitle(pid, 0, True)
        finally:
            blocker.cancel()
            await asyncio.gather(blocker, return_exceptions=True)
            mgr._tasks.pop(pid, None)

    assert _run(run()) == {"status": "running", "scene_index": 0, "started": False}
    store.close()


def test_set_all_subtitles_adds_to_every_scene(tmp_path):
    """Adding subtitles to all scenes burns each one and re-assembles once."""
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        media.calls.clear()
        assert await mgr.set_all_subtitles(pid, True) == {
            "status": "queued", "started": True, "scenes": [0, 1]}
        assert store.get_poem(pid)["scenes"][0]["subtitle_status"] == "generating"
        await mgr._tasks[f"{pid}_subtitle"]
        return store.get_poem(pid)

    final = _run(run())
    scenes = final["scenes"]
    assert all(s["subtitle_status"] == "done" for s in scenes)
    assert all(s["subtitle_video_path"] for s in scenes)
    # each scene was burned
    burns = [c for c in media.calls if c[0] == "burn_subtitle"]
    assert len(burns) == 2
    # the final film was re-assembled only once (not once per scene)
    concats = [c for c in media.calls if c[0] == "concat_videos"]
    assert len(concats) == 1
    store.close()


def test_set_all_subtitles_removes_from_every_scene(tmp_path):
    """Removing all subtitles clears each one and re-assembles once."""
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        # first add subtitles to all scenes
        await mgr.set_all_subtitles(pid, True)
        await mgr._tasks[f"{pid}_subtitle"]
        media.calls.clear()
        # then remove them all
        assert await mgr.set_all_subtitles(pid, False) == {
            "status": "queued", "started": True, "scenes": [0, 1]}
        await mgr._tasks[f"{pid}_subtitle"]
        return store.get_poem(pid)

    final = _run(run())
    scenes = final["scenes"]
    assert all(s["subtitle_video_path"] is None for s in scenes)
    # the final film was re-assembled only once
    concats = [c for c in media.calls if c[0] == "concat_videos"]
    assert len(concats) == 1
    store.close()


def test_set_all_subtitles_unchanged(tmp_path):
    """When all scenes already have subtitles, adding again is a no-op."""
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        await mgr.set_all_subtitles(pid, True)
        await mgr._tasks[f"{pid}_subtitle"]
        media.calls.clear()
        # all scenes already subtitled -> nothing to do
        return await mgr.set_all_subtitles(pid, True)

    result = _run(run())
    assert result == {"status": "unchanged", "started": False}
    store.close()


def test_set_all_subtitles_rejected_while_running(tmp_path):
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        blocker = asyncio.create_task(asyncio.sleep(10))
        mgr._tasks[pid] = blocker
        try:
            return await mgr.set_all_subtitles(pid, True)
        finally:
            blocker.cancel()
            await asyncio.gather(blocker, return_exceptions=True)
            mgr._tasks.pop(pid, None)

    assert _run(run()) == {"status": "running", "started": False}
    store.close()


def test_clarity_change_applies_from_next_scene(tmp_path):
    """Changing megapixels mid-run is picked up by the next scene only."""
    mgr, store, media, jobs, settings = _make(tmp_path)
    current: dict[str, str] = {}

    async def fake_llm(scene_text, **kwargs):
        if "举头" in scene_text:  # between scene 1 and scene 2 of the run
            assert await mgr.set_megapixels(current["id"], 0.5) is True
        return f"提示词：{scene_text}"

    mgr._llm = fake_llm

    async def run():
        job = await mgr.submit(POEM)
        current["id"] = job["id"]
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    assert final["status"] == "completed"
    assert [p["megapixels"] for p in jobs.submitted] == [0.1, 0.5]
    assert final["config"]["megapixels"] == 0.5
    # each scene remembers the clarity it was generated with
    assert [s["megapixels"] for s in final["scenes"]] == [0.1, 0.5]
    # unknown job
    assert _run(mgr.set_megapixels("nope", 0.5)) is False
    store.close()


def test_cancel_does_not_leave_storyboard_generating(tmp_path):
    """A run stopped while Qwen is writing must not keep the storyboard (or a
    scene) in a generating state, otherwise the UI shows endless progress."""
    gate = asyncio.Event()
    release = asyncio.Event()
    prompts = 0

    async def slow_llm(scene_text, **kwargs):
        nonlocal prompts
        prompts += 1
        if prompts > 1:  # scene 2's prompt is still being written
            await gate.wait()
        return "提示词"

    mgr, store, media, jobs, settings = _make(tmp_path, llm_fn=slow_llm)
    # scene 1's video submission stays in flight until the test releases it
    real_submit = jobs.submit

    async def blocking_submit(params, *args, **kwargs):
        await release.wait()
        return await real_submit(params, *args, **kwargs)

    jobs.submit = blocking_submit

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        for _ in range(200):
            scenes = store.get_poem(pid)["scenes"]
            if scenes[0]["status"] == "generating":
                break
            await asyncio.sleep(0.01)
        mgr._tasks[pid].cancel()
        await asyncio.gather(mgr._tasks[pid], return_exceptions=True)
        return store.get_poem(pid)

    final = _run(run())
    assert final["status"] == "cancelled"
    assert final["storyboard_status"] == "failed"
    assert "尚未生成" in final["storyboard_error"]
    # the scene whose video was in flight is waiting again
    assert [s["status"] for s in final["scenes"]] == ["pending", "pending"]
    release.set()
    store.close()


async def _fake_tts(text, output_path, **kwargs):
    Path(output_path).write_bytes(b"mp3")
    return Path(output_path)


def test_synthesize_scene_audio_refills_missing_recitation(tmp_path, monkeypatch):
    """Synthesizing one scene's recitation leaves the videos alone and, for a
    completed job, assembles the final film again."""
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        scenes = store.get_poem(pid)["scenes"]
        scenes[0]["audio_path"] = None  # as left behind by a failed synthesis
        store.update_poem(pid, scenes=scenes)
        jobs.submitted.clear()
        media.calls.clear()
        assert await mgr.synthesize_scene_audio(pid, 0) == {
            "status": "queued", "scene_index": 0, "started": True}
        # the frontend sees the generating state immediately
        assert store.get_poem(pid)["scenes"][0]["audio_status"] == "generating"
        await mgr._tasks[f"{pid}_audio"]
        # unknown scene / unknown job
        assert await mgr.synthesize_scene_audio(pid, 9) is None
        assert await mgr.synthesize_scene_audio("nope", 0) is None
        return store.get_poem(pid)

    final = _run(run())
    scene = final["scenes"][0]
    assert scene["audio_status"] == "done" and scene["audio_error"] is None
    # the recitation is aligned with its video and that copy is the one used
    assert scene["audio_path"].endswith("s0.wav")
    fits = [c for c in media.calls if c[0] == "fit_audio"]
    assert [(c[1], c[2]) for c in fits] == [
        (str(Path(scene["audio_path"]).with_suffix(".mp3")), final["scenes"][0]["duration"])
    ]
    # no video was generated again, but the final film was assembled again
    assert jobs.submitted == []
    assert any(c[0] == "mix" for c in media.calls)
    assert final["status"] == "completed" and final["output"]
    store.close()


def test_synthesize_scene_audio_failure_is_reported(tmp_path, monkeypatch):
    from app import poem_jobs

    async def broken_tts(*args, **kwargs):
        raise RuntimeError("tts down")

    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)  # first run: recitation works
        pid = job["id"]
        await mgr._tasks[pid]
        monkeypatch.setattr(poem_jobs.tts, "synthesize", broken_tts)
        media.calls.clear()
        await mgr.synthesize_scene_audio(pid, 1)
        await mgr._tasks[f"{pid}_audio"]
        return store.get_poem(pid)

    final = _run(run())
    scene = final["scenes"][1]
    assert scene["audio_status"] == "failed"
    assert "tts down" in scene["audio_error"]
    assert scene["audio_path"] is None
    # the job itself is untouched and nothing was assembled again
    assert final["status"] == "completed"
    assert not any(c[0] == "mix" for c in media.calls)
    store.close()


def test_synthesize_scene_audio_rejected_while_running(tmp_path, monkeypatch):
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        blocker = asyncio.create_task(asyncio.sleep(10))
        mgr._tasks[pid] = blocker
        try:
            return await mgr.synthesize_scene_audio(pid, 0)
        finally:
            blocker.cancel()
            await asyncio.gather(blocker, return_exceptions=True)
            mgr._tasks.pop(pid, None)

    assert _run(run()) == {"status": "running", "scene_index": 0, "started": False}
    store.close()


def test_reassemble_uses_latest_scene_media(tmp_path, monkeypatch):
    """Re-assembly merges the scene videos currently on record, nothing is generated."""
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        # as after regenerating one scene: its clip is the only thing that changed
        videos = [s["video_path"] for s in store.get_poem(pid)["scenes"]]
        jobs.submitted.clear()
        media.calls.clear()
        assert await mgr.reassemble(pid) == {"status": "queued", "started": True}
        assert store.get_poem(pid)["status"] == "running"
        await mgr._tasks[f"{pid}_assemble"]
        final = store.get_poem(pid)
        # unknown job / job without any scene video
        assert await mgr.reassemble("nope") is None
        scenes = final["scenes"]
        for scene in scenes:
            scene["video_path"] = None
        store.update_poem(pid, scenes=scenes)
        assert await mgr.reassemble(pid) == {"status": "empty", "started": False}
        return videos, final

    videos, final = _run(run())
    # nothing was generated again; the clips on record were merged
    assert jobs.submitted == []
    concat = [c for c in media.calls if c[0] == "concat_videos"]
    assert [c[1] for c in concat] == [videos]
    assert any(c[0] == "mix" for c in media.calls)
    assert final["status"] == "completed" and final["progress"] == 1.0
    assert final["output"] and final["error"] is None
    store.close()


def test_reassemble_failure_keeps_previous_state(tmp_path, monkeypatch):
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        old_output = store.get_poem(pid)["output"]

        async def broken_concat(*args, **kwargs):
            raise RuntimeError("ffmpeg crashed")

        media.concat_videos = broken_concat
        await mgr.reassemble(pid)
        await mgr._tasks[f"{pid}_assemble"]
        # a cancelled, partly generated job must stay resumable
        store.update_poem(pid, status="cancelled")
        await mgr.reassemble(pid)
        await mgr._tasks[f"{pid}_assemble"]
        return store.get_poem(pid), old_output

    final, old_output = _run(run())
    assert final["status"] == "cancelled"
    assert "成片重新合成失败" in final["error"] and "ffmpeg crashed" in final["error"]
    # the previously completed job keeps its film
    assert final["output"] == old_output
    store.close()


def test_reassemble_rejected_while_running(tmp_path, monkeypatch):
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        blocker = asyncio.create_task(asyncio.sleep(10))
        mgr._tasks[pid] = blocker
        try:
            return await mgr.reassemble(pid)
        finally:
            blocker.cancel()
            await asyncio.gather(blocker, return_exceptions=True)
            mgr._tasks.pop(pid, None)

    assert _run(run()) == {"status": "running", "started": False}
    store.close()


def _recording_tts(calls: list):
    async def fake(text, output_path, **kwargs):
        calls.append({"text": text, **kwargs})
        Path(output_path).write_bytes(b"mp3")
        return Path(output_path)

    return fake


def test_recitation_plan_directs_every_scene(tmp_path, monkeypatch):
    """Qwen plans the recitation from the whole poem; each scene is then
    synthesized with its own instruction and emotion."""
    from app import poem_jobs

    tts_calls: list = []
    planned: list = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))

    async def recite(poem, scene_texts, **kwargs):
        planned.append((poem, scene_texts, kwargs["durations"]))
        return await _default_recite(poem, scene_texts)

    mgr, store, media, jobs, settings = _make(tmp_path, recite_fn=recite)

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    texts = [s["text"] for s in final["scenes"]]
    # one plan for the whole poem, with the clip length of every scene
    assert planned == [(POEM, texts, [float(estimate_duration(t)) for t in texts])]
    assert [s["recite_instruction"] for s in final["scenes"]] == [
        "用普通话朗诵第1镜。", "用普通话朗诵第2镜。"]
    assert [s["recite_emotion"] for s in final["scenes"]] == ["", "sad"]
    assert [(c["text"], c["instruction"], c["emotion"]) for c in tts_calls] == [
        (texts[0], "用普通话朗诵第1镜。", None),
        (texts[1], "用普通话朗诵第2镜。", "sad"),
    ]
    assert final["status"] == "completed"
    store.close()


def test_failed_recitation_plan_falls_back_to_the_configured_instruction(
    tmp_path, monkeypatch
):
    from app import poem_jobs

    tts_calls: list = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))

    async def broken(*args, **kwargs):
        raise RuntimeError("qwen down")

    mgr, store, media, jobs, settings = _make(tmp_path, recite_fn=broken)

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    final = _run(run())
    # the film is still made, recited with the configured instruction
    assert final["status"] == "completed"
    assert all("recite_instruction" not in s for s in final["scenes"])
    assert [(c["instruction"], c["emotion"]) for c in tts_calls] == [
        (settings.poem_tts_instruction, None)
    ] * 2
    store.close()


def test_recitation_plan_disabled(tmp_path, monkeypatch):
    from app import poem_jobs

    tts_calls: list = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))

    async def never(*args, **kwargs):
        raise AssertionError("recitation planning is disabled")

    mgr, store, media, jobs, settings = _make(tmp_path, recite_fn=never)
    settings = mgr.settings = dataclasses.replace(settings, poem_recitation_llm=False)

    async def run():
        job = await mgr.submit(POEM)
        await mgr._tasks[job["id"]]
        return store.get_poem(job["id"])

    assert _run(run())["status"] == "completed"
    assert {c["instruction"] for c in tts_calls} == {settings.poem_tts_instruction}
    store.close()


def test_scene_audio_plans_a_job_made_without_a_recitation_plan(
    tmp_path, monkeypatch
):
    """A job from before recitation planning gets its plan when a scene's
    recitation is synthesized again; scenes that have one keep it."""
    from app import poem_jobs

    tts_calls: list = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        scenes = store.get_poem(pid)["scenes"]
        scenes[0]["recite_instruction"] = "用普通话朗诵，已有的指导。"
        del scenes[1]["recite_instruction"], scenes[1]["recite_emotion"]
        del scenes[1]["recite_style"]
        store.update_poem(pid, scenes=scenes)
        tts_calls.clear()
        await mgr.synthesize_scene_audio(pid, 1)
        await mgr._tasks[f"{pid}_audio"]
        return store.get_poem(pid)

    final = _run(run())
    assert final["scenes"][0]["recite_instruction"] == "用普通话朗诵，已有的指导。"
    assert final["scenes"][1]["recite_instruction"] == "用普通话朗诵第2镜。"
    assert [(c["instruction"], c["emotion"]) for c in tts_calls] == [
        ("用普通话朗诵第2镜。", "sad")
    ]
    assert final["scenes"][1]["audio_status"] == "done"
    store.close()


def test_a_plan_in_an_older_recitation_style_is_written_again(
    tmp_path, monkeypatch
):
    """Plans from before the restrained style are neither used nor kept."""
    from app import llm, poem_jobs

    tts_calls: list = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        scenes = store.get_poem(pid)["scenes"]
        for scene in scenes:  # as written by the first, theatrical prompt
            scene["recite_instruction"] = "用普通话朗诵，‘故乡’二字放慢拖长。"
            scene["recite_emotion"] = "excited"
            del scene["recite_style"]
        store.update_poem(pid, scenes=scenes)
        tts_calls.clear()
        await mgr.synthesize_scene_audio(pid, 1)
        await mgr._tasks[f"{pid}_audio"]
        return store.get_poem(pid)

    final = _run(run())
    assert [s["recite_instruction"] for s in final["scenes"]] == [
        "用普通话朗诵第1镜。", "用普通话朗诵第2镜。"]
    assert {s["recite_style"] for s in final["scenes"]} == {llm.RECITATION_STYLE}
    assert [(c["instruction"], c["emotion"]) for c in tts_calls] == [
        ("用普通话朗诵第2镜。", "sad")
    ]
    store.close()


def test_a_plan_in_an_older_recitation_style_is_not_used(tmp_path, monkeypatch):
    from app import poem_jobs

    tts_calls: list = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))
    mgr, store, media, jobs, settings = _make(tmp_path)
    scene = {"text": "举头望明月，低头思故乡。",
             "recite_instruction": "用普通话朗诵，激昂。", "recite_emotion": "excited"}
    _run(mgr._synthesize(scene, tmp_path / "a.mp3", None))
    assert [(c["instruction"], c["emotion"]) for c in tts_calls] == [
        (settings.poem_tts_instruction, None)
    ]
    store.close()


def test_synthesize_all_audio_recites_every_scene_and_assembles_once(
    tmp_path, monkeypatch
):
    """The recitations of all scenes are synthesized again from one plan and
    the final film is assembled once, not once per scene."""
    from app import poem_jobs

    tts_calls: list = []
    planned: list = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))

    async def recite(poem, scene_texts, **kwargs):
        planned.append(scene_texts)
        return await _default_recite(poem, scene_texts)

    mgr, store, media, jobs, settings = _make(tmp_path, recite_fn=recite)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        scenes = store.get_poem(pid)["scenes"]
        for scene in scenes:  # 旧风格的朗诵规划需要重写
            del scene["recite_style"]
        store.update_poem(pid, scenes=scenes)
        await mgr.set_all_subtitles(pid, True)
        await mgr._tasks[f"{pid}_subtitle"]
        old_clips = [(s["video_path"], s["subtitle_video_path"])
                     for s in store.get_poem(pid)["scenes"]]
        tts_calls.clear()
        planned.clear()
        media.calls.clear()
        jobs.submitted.clear()
        assert await mgr.synthesize_all_audio(pid) == {
            "status": "queued", "started": True, "scenes": [0, 1]}
        assert {s["audio_status"] for s in store.get_poem(pid)["scenes"]} == {
            "generating"}
        await mgr._tasks[f"{pid}_audio"]
        assert await mgr.synthesize_all_audio("nope") is None
        final = store.get_poem(pid)
        assert [(s["video_path"], s["subtitle_video_path"])
                for s in final["scenes"]] == old_clips
        assert not any(s.get("audio_batch_status") for s in final["scenes"])
        return final

    final = _run(run())
    assert len(planned) == 1
    assert [(c["instruction"], c["emotion"]) for c in tts_calls] == [
        ("用普通话朗诵第1镜。", None), ("用普通话朗诵第2镜。", "sad")]
    assert all(s["audio_status"] == "done" and s["audio_path"] for s in final["scenes"])
    assert jobs.submitted == []
    assert len([c for c in media.calls if c[0] == "concat_videos"]) == 1
    assert final["status"] == "completed"
    store.close()


def test_synthesize_all_audio_reports_each_failed_scene(tmp_path, monkeypatch):
    from app import poem_jobs

    async def flaky_tts(text, output_path, **kwargs):
        if "疑是地上霜" in text:
            raise RuntimeError("tts down")
        Path(output_path).write_bytes(b"mp3")
        return Path(output_path)

    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        monkeypatch.setattr(poem_jobs.tts, "synthesize", flaky_tts)
        await mgr.synthesize_all_audio(pid)
        await mgr._tasks[f"{pid}_audio"]
        return store.get_poem(pid)

    first, second = _run(run())["scenes"]
    assert first["audio_status"] == "failed" and "tts down" in first["audio_error"]
    assert first["audio_path"] is None
    # the other scene is still recited
    assert second["audio_status"] == "done" and second["audio_path"]
    store.close()


def test_synthesize_all_audio_rejected_while_running_or_without_video(
    tmp_path, monkeypatch
):
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        blocker = asyncio.create_task(asyncio.sleep(10))
        mgr._tasks[pid] = blocker
        try:
            running = await mgr.synthesize_all_audio(pid)
        finally:
            blocker.cancel()
            await asyncio.gather(blocker, return_exceptions=True)
            mgr._tasks.pop(pid, None)
        scenes = store.get_poem(pid)["scenes"]
        for scene in scenes:
            scene["video_path"] = None
        store.update_poem(pid, scenes=scenes)
        return running, await mgr.synthesize_all_audio(pid)

    running, empty = _run(run())
    assert running == {"status": "running", "started": False}
    assert empty == {"status": "empty", "started": False}
    store.close()


def test_synthesize_all_audio_stays_busy_until_assembly_finishes(tmp_path, monkeypatch):
    """所有语音已完成时，仍需等待成片拼接并阻止重复提交。"""
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        entered, release = asyncio.Event(), asyncio.Event()
        assemble = mgr._assemble_after_edit

        async def paused_assembly(*args):
            entered.set()
            await release.wait()
            await assemble(*args)

        monkeypatch.setattr(mgr, "_assemble_after_edit", paused_assembly)
        await mgr.synthesize_all_audio(pid)
        await asyncio.wait_for(entered.wait(), timeout=5)
        try:
            scenes = store.get_poem(pid)["scenes"]
            assert all(s["audio_status"] == "done" for s in scenes)
            assert scenes[-1]["audio_batch_status"] == "assembling"
            assert await mgr.synthesize_all_audio(pid) == {
                "status": "running", "started": False}
            assert (await mgr.synthesize_scene_audio(pid, 0))["started"] is False
        finally:
            release.set()
            await mgr._tasks[f"{pid}_audio"]
        assert not store.get_poem(pid)["scenes"][-1]["audio_batch_status"]

    _run(run())
    store.close()


def test_synthesize_all_audio_cancellation_clears_generating_status(tmp_path, monkeypatch):
    """中断时恢复未完成分镜的状态，避免页面无限轮询。"""
    from app import poem_jobs

    monkeypatch.setattr(poem_jobs.tts, "synthesize", _fake_tts)
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        entered = asyncio.Event()

        async def paused_tts(*args, **kwargs):
            entered.set()
            await asyncio.Future()

        monkeypatch.setattr(poem_jobs.tts, "synthesize", paused_tts)
        await mgr.synthesize_all_audio(pid)
        await asyncio.wait_for(entered.wait(), timeout=5)
        task = mgr._tasks[f"{pid}_audio"]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return store.get_poem(pid)

    scenes = _run(run())["scenes"]
    assert all(s["audio_status"] == "failed" for s in scenes)
    assert all("已中断" in s["audio_error"] for s in scenes)
    assert not scenes[-1]["audio_batch_status"]
    store.close()


def test_synthesize_all_audio_skips_scenes_without_a_video(tmp_path, monkeypatch):
    from app import poem_jobs

    tts_calls = []
    monkeypatch.setattr(poem_jobs.tts, "synthesize", _recording_tts(tts_calls))
    mgr, store, media, jobs, settings = _make(tmp_path)

    async def run():
        job = await mgr.submit(POEM)
        pid = job["id"]
        await mgr._tasks[pid]
        scenes = store.get_poem(pid)["scenes"]
        scenes[1].update(status="pending", video_path=None, audio_path=None)
        store.update_poem(pid, status="cancelled", scenes=scenes)
        skipped = dict(scenes[1])
        tts_calls.clear()
        assert await mgr.synthesize_all_audio(pid) == {
            "status": "queued", "started": True, "scenes": [0]}
        await mgr._tasks[f"{pid}_audio"]
        final = store.get_poem(pid)
        assert final["status"] == "cancelled"
        assert final["scenes"][1] == skipped

    _run(run())
    assert len(tts_calls) == 1
    store.close()
