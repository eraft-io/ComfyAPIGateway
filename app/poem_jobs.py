"""Poem-video orchestration: split a poem, generate each scene with MiniMax H3,
then concatenate the clips.

Each scene's prompt carries an ``Audio:`` directive so H3 natively recites the
corresponding poem line (no external TTS). The per-scene video length is
estimated from the line's character count so the recitation fits. Because every
clip already contains its own recitation audio, assembly is a single
``concat_videos`` call that stitches video and audio together in scene order.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import llm
from .comfyui import ComfyUIError
from .config import Settings
from .jobs import JobManager
from .media import MediaError, MediaTools
from .poem import (
    DEFAULT_STYLE,
    audio_directive,
    derive_title,
    estimate_duration,
    scene_prompt,
    split_poem,
)
from .store import TERMINAL_STATES, JobStore
from .workflow import WorkflowError

logger = logging.getLogger(__name__)

# Optional storyboard generator override (defaults to ``llm.generate_storyboard``).
LlmFn = Callable[..., Awaitable[list]]

# ResolutionSelector enforces a 0.1 MP floor; retries must never drop below it.
MIN_MEGAPIXELS = 0.1


class PoemJobManager:
    def __init__(
        self,
        settings: Settings,
        jobs: JobManager,
        store: JobStore,
        media: MediaTools,
        llm_fn: LlmFn | None = None,
    ) -> None:
        self.settings = settings
        self.jobs = jobs
        self.store = store
        self.media = media
        self._llm = llm_fn
        self._tasks: dict[str, asyncio.Task] = {}
        self._stopping = False

    async def aclose(self) -> None:
        self._stopping = True
        for task in list(self._tasks.values()):
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    # -- submit -------------------------------------------------------------
    async def submit(
        self,
        poem: str,
        title: str | None = None,
        voice: str | None = None,
        style: str = DEFAULT_STYLE,
        aspect_ratio: str = "16:9 (Widescreen)",
        megapixels: float = 0.1,
    ) -> dict[str, Any]:
        lines = split_poem(poem, self.settings.poem_max_scenes)
        if not lines:
            raise ValueError("poem is empty")
        voice = voice or self.settings.poem_voice
        scenes = [
            {
                "index": i,
                "text": line,
                "prompt": scene_prompt(line, style),
                "status": "pending",
                "video_job_id": None,
                "video_path": None,
                "duration": None,
                "error": None,
            }
            for i, line in enumerate(lines)
        ]
        config = {
            "aspect_ratio": aspect_ratio,
            "megapixels": megapixels,
            "fps": 24,
        }
        job = await asyncio.to_thread(
            self.store.create_poem,
            poem,
            derive_title(poem, title),
            voice,
            style,
            scenes,
            "queued",
            config,
        )
        task = asyncio.create_task(self._run(job["id"]))
        self._tasks[job["id"]] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job["id"], None))
        return job

    async def cancel(self, poem_id: str) -> dict[str, Any] | None:
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        task = self._tasks.get(poem_id)
        if task:
            task.cancel()
        return await asyncio.to_thread(
            self.store.update_poem, poem_id, status="cancelled"
        )

    # -- orchestration ------------------------------------------------------
    async def _run(self, poem_id: str) -> None:
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return
        scenes: list[dict] = job["scenes"]
        cfg = job["config"]
        voice = job["voice"] or self.settings.poem_voice
        work_dir = self.settings.poem_outputs_dir / poem_id
        await asyncio.to_thread(work_dir.mkdir, parents=True, exist_ok=True)
        video_paths: list[str] = []
        try:
            await asyncio.to_thread(self.store.update_poem, poem_id, status="running")
            # Qwen interprets the whole poem and rebuilds the storyboard; on any
            # failure we keep the template-based scenes produced at submit time.
            shots = await self._interpret(job["poem"])
            if shots:
                scenes = self._scenes_from_shots(shots)
                await asyncio.to_thread(
                    self.store.update_poem, poem_id, scenes=scenes, progress=0.02
                )
            total = len(scenes)
            for i, scene in enumerate(scenes):
                if self._stopping:
                    return
                await self._do_scene(poem_id, scenes, scene, work_dir, i, cfg, voice)
                video_paths.append(scene["video_path"])
                scene["status"] = "done"
                progress = (i + 1) / total * 0.9
                await asyncio.to_thread(
                    self.store.update_poem, poem_id, scenes=scenes, progress=progress
                )
            # assemble: each clip already carries its own H3 recitation audio,
            # so a single concat stitches video + audio together in scene order.
            w, h, fps = await self.media.probe_video_spec(video_paths[0])
            await asyncio.to_thread(self.store.update_poem, poem_id, progress=0.95)
            final = work_dir / "final.mp4"
            await self.media.concat_videos(video_paths, final, w, h, fps)
            duration = await self.media.probe_duration(final)
            output = {
                "filename": "final.mp4",
                "local_path": str(final),
                "size": final.stat().st_size,
                "duration": duration,
                "width": w,
                "height": h,
            }
            await asyncio.to_thread(
                self.store.update_poem,
                poem_id,
                status="completed",
                progress=1.0,
                output=output,
                scenes=scenes,
            )
        except asyncio.CancelledError:
            await asyncio.to_thread(self.store.update_poem, poem_id, status="cancelled")
            raise
        except Exception as exc:  # noqa: BLE001 - report failure to the caller
            logger.exception("poem job %s failed", poem_id)
            await asyncio.to_thread(
                self.store.update_poem, poem_id, status="failed", error=str(exc), scenes=scenes
            )

    async def _interpret(self, poem: str) -> list | None:
        """Ask Qwen for a storyboard; return shots or ``None`` to fall back."""
        if not self.settings.poem_use_llm:
            return None
        if not self.settings.qwen_api_key:
            logger.info("DASHSCOPE_API_KEY not set; using template prompts")
            return None
        fn = self._llm or llm.generate_storyboard
        try:
            shots = await fn(
                poem,
                api_key=self.settings.qwen_api_key,
                base_url=self.settings.qwen_base_url,
                model=self.settings.qwen_model,
                max_shots=self.settings.poem_max_scenes,
            )
        except Exception as exc:  # noqa: BLE001 - any LLM failure falls back
            logger.warning("storyboard generation failed, using template: %s", exc)
            return None
        if not shots:
            return None
        logger.info("Qwen storyboard: %d shots", len(shots))
        for i, shot in enumerate(shots, 1):
            style = getattr(shot, "style", "") or ""
            text = getattr(shot, "text", "")
            prompt = getattr(shot, "prompt", "")
            logger.info(
                "Qwen shot %d/%d [style=%s]\n  text: %s\n  prompt: %s",
                i, len(shots), style, text, prompt,
            )
        return shots

    def _scenes_from_shots(self, shots: list) -> list[dict]:
        """Turn storyboard shots into scene dicts (prompt carries the style)."""
        return [
            {
                "index": i,
                "text": shot.text,
                "prompt": shot.prompt,
                "style": shot.style,
                "status": "pending",
                "video_job_id": None,
                "video_path": None,
                "duration": None,
                "error": None,
            }
            for i, shot in enumerate(shots)
        ]

    async def _do_scene(
        self,
        poem_id: str,
        scenes: list[dict],
        scene: dict,
        work_dir: Path,
        i: int,
        cfg: dict,
        voice: str,
    ) -> None:
        # H3 recites natively: append the Audio directive to the visual prompt and
        # size the clip from the line's character count so the recitation fits.
        scene["status"] = "generating"
        await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)
        full_prompt = f"{scene['prompt']}\n\n{audio_directive(scene['text'], voice)}"
        duration = estimate_duration(scene["text"])
        params = {
            "prompt": full_prompt,
            "duration": duration,
            "megapixels": cfg["megapixels"],
            "turbo_mode": True,
            "aspect_ratio": cfg["aspect_ratio"],
            "fps": cfg["fps"],
            "filename_prefix": f"poem/{poem_id}/s{i}",
        }
        video_path, actual = await self._gen_scene(params, cfg["megapixels"], i)
        scene["video_path"] = video_path
        scene["duration"] = actual

    async def _gen_scene(
        self, params: dict, megapixels: float, i: int
    ) -> tuple[str, float]:
        last_error = "unknown error"
        for attempt in range(2):
            p = dict(params)
            if attempt == 1:
                # Reduce resolution on retry, but never below the node's 0.1 MP floor.
                p["megapixels"] = max(MIN_MEGAPIXELS, round(megapixels * 0.6, 3))
            try:
                job = await self.jobs.submit(p, workflow="t2v")
            except (WorkflowError, ComfyUIError) as exc:
                # A rejected prompt (e.g. transient upstream outage) is retryable.
                last_error = str(exc)
                logger.warning("scene %d attempt %d submit failed: %s", i, attempt + 1, last_error)
                continue
            result = await self._wait_job(job["id"])
            if result["status"] == "completed" and result.get("outputs"):
                video_path = result["outputs"][0]["local_path"]
                actual = await self.media.probe_duration(video_path)
                return video_path, actual
            last_error = result.get("error") or result["status"]
            logger.warning("scene %d attempt %d failed: %s", i, attempt + 1, last_error)
        raise MediaError(f"scene {i} generation failed: {last_error}")

    async def _wait_job(self, job_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.settings.job_timeout_seconds
        while time.monotonic() < deadline:
            job = await asyncio.to_thread(self.store.get, job_id)
            if job and job["status"] in TERMINAL_STATES:
                return job
            await asyncio.sleep(self.settings.poll_interval_seconds)
        raise MediaError(f"scene job {job_id} timed out")