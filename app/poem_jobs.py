"""Poem-video orchestration: split a poem, generate each scene with MiniMax H3,
then concatenate the clips.

Before the first scene starts, Qwen reads the whole poem and re-cuts it into
scenes that follow the poem's meaning and a length one clip can carry; the
punctuation split done at submit time is only a placeholder for the page.
Each scene's recitation is synthesized separately with Qwen-Audio-TTS
(Bailian) after the video is produced; Qwen reads the whole poem first and
writes how every scene is to be recited, so the lines keep one emotional arc.
The per-scene video length is estimated from the line's character
count. Assembly is a single ``concat_videos`` call that stitches video clips
together in scene order.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from . import llm, tts
from .comfyui import ComfyUIError
from .config import Settings
from .jobs import JobManager
from .media import MediaError, MediaTools
from .poem import (
    DEFAULT_STYLE,
    derive_title,
    estimate_duration,
    scene_prompt,
    split_poem,
)
from .store import TERMINAL_STATES, JobStore
from .workflow import WorkflowError

logger = logging.getLogger(__name__)

# Optional per-scene prompt generator override (defaults to
# ``llm.generate_scene_prompt``); same signature: (scene_text, *, api_key,
# base_url, model, timeout) -> prompt str.
LlmFn = Callable[..., Awaitable[str]]

# Optional semantic-segmentation override (defaults to ``llm.segment_poem``);
# same signature: (poem, *, api_key, base_url, model, max_segments) -> list[str].
SegmentFn = Callable[..., Awaitable[list[str]]]

# Optional recitation-planning override (defaults to ``llm.generate_recitations``);
# same signature: (poem, scene_texts, *, durations, api_key, base_url, model)
# -> list[llm.Recitation].
ReciteFn = Callable[..., Awaitable[list[llm.Recitation]]]

# ResolutionSelector enforces a 0.1 MP floor; retries must never drop below it.
MIN_MEGAPIXELS = 0.1


class StoryboardError(RuntimeError):
    """Raised when scene prompts cannot be generated (never fall back to templates)."""


async def _pending_scenes(scenes: list[dict]):
    """Yield the scenes that still need a video (resume support)."""
    for scene in scenes:
        if not (scene["status"] == "done" and scene.get("video_path")):
            yield scene


def _directed(scene: dict) -> bool:
    """Whether the scene has a recitation plan in the current style."""
    return (
        "recite_instruction" in scene
        and scene.get("recite_style") == llm.RECITATION_STYLE
    )


class PoemJobManager:
    def __init__(
        self,
        settings: Settings,
        jobs: JobManager,
        store: JobStore,
        media: MediaTools,
        llm_fn: LlmFn | None = None,
        segment_fn: SegmentFn | None = None,
        recite_fn: ReciteFn | None = None,
    ) -> None:
        self.settings = settings
        self.jobs = jobs
        self.store = store
        self.media = media
        self._llm = llm_fn
        self._segment = segment_fn
        self._recite = recite_fn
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
        max_scenes: int | None = None,
    ) -> dict[str, Any]:
        # "auto" keeps the short-poem default but grows with the poem, so a
        # long piece is not squeezed into a few overlong scenes.
        limit = max_scenes or llm.auto_scene_count(
            poem, self.settings.poem_max_scenes
        )
        lines = split_poem(poem, limit)
        if not lines:
            raise ValueError("poem is empty")
        voice = voice or self.settings.poem_voice
        # Punctuation split: only a placeholder the page can show right away.
        # The poem is re-cut semantically before the first scene is generated.
        scenes = self._scenes_from_lines(lines, style)
        config = {
            "aspect_ratio": aspect_ratio,
            "megapixels": megapixels,
            "fps": 24,
            "max_scenes": limit,
            "segmented": False,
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

    @staticmethod
    def _scenes_from_lines(lines: list[str], style: str) -> list[dict]:
        """Build fresh pending scenes, one per poem line."""
        return [
            {
                "index": i,
                "text": line,
                "prompt": scene_prompt(line, style),
                "status": "pending",
                "video_job_id": None,
                "video_path": None,
                "audio_path": None,
                "duration": None,
                "error": None,
            }
            for i, line in enumerate(lines)
        ]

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

    async def delete(self, poem_id: str) -> bool:
        """Cancel a running job (if any) and remove its record and artifacts."""
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return False
        task = self._tasks.get(poem_id)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        removed = await asyncio.to_thread(self.store.delete_poem, poem_id)
        await asyncio.to_thread(
            shutil.rmtree, self.settings.poem_outputs_dir / poem_id,
            ignore_errors=True,
        )
        return removed

    async def regenerate_scene(
        self, poem_id: str, scene_index: int, *, new_prompt: bool = False
    ) -> dict | None:
        """Reset one scene and re-run the job to rebuild its video.

        With ``new_prompt=True`` the scene's prompt is first rewritten by Qwen
        (in the background) while the scene is already reset, so the frontend
        immediately shows it as pending. Returns ``None`` when the job or the
        scene does not exist.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        scenes = job["scenes"]
        if scene_index < 0 or scene_index >= len(scenes):
            return None
        scene = scenes[scene_index]
        scene.update(
            status="pending", video_path=None, audio_path=None,
            duration=None, error=None, megapixels=None, resolution=None,
            audio_status=None, audio_error=None, audio_updated_at=None,
            audio_tempo=None,
            subtitle_video_path=None, subtitle_status=None,
            subtitle_error=None, subtitle_updated_at=None,
        )
        await asyncio.to_thread(
            self.store.update_poem, poem_id,
            scenes=scenes, status="running", progress=0.0,
        )
        await self.restart(
            poem_id, use_stored_prompts=True,
            rewrite_scene=scene_index if new_prompt else None,
        )
        return {"status": "queued", "scene_index": scene_index, "new_prompt": new_prompt}

    async def restart(
        self,
        poem_id: str,
        *,
        use_stored_prompts: bool = False,
        rewrite_scene: int | None = None,
    ) -> None:
        """(Re)start the background run for a job, cancelling any active one."""
        old = self._tasks.get(poem_id)
        if old and not old.done():
            old.cancel()
            await asyncio.gather(old, return_exceptions=True)
        task = asyncio.create_task(
            self._rewrite_then_run(poem_id, rewrite_scene, use_stored_prompts)
        )
        self._tasks[poem_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(poem_id, None))

    async def _rewrite_then_run(
        self, poem_id: str, rewrite_scene: int | None, use_stored_prompts: bool
    ) -> None:
        if rewrite_scene is not None:
            job = await asyncio.to_thread(self.store.get_poem, poem_id)
            if job and 0 <= rewrite_scene < len(job["scenes"]):
                scene = job["scenes"][rewrite_scene]
                prompt = await self._scene_prompt(scene["text"])
                if not prompt:
                    raise StoryboardError(
                        f"scene {rewrite_scene + 1} prompt rewrite failed after 3 attempts"
                    )
                scene["prompt"] = prompt
                scene["style"] = "3D现代动画"
                await asyncio.to_thread(
                    self.store.update_poem, poem_id, scenes=job["scenes"]
                )
        await self._run(poem_id, use_stored_prompts=use_stored_prompts)

    async def set_megapixels(self, poem_id: str, megapixels: float) -> bool:
        """Change the video clarity of a job.

        A running job picks the new value up for the next scene it starts;
        scenes that already have a video are untouched.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return False
        await asyncio.to_thread(
            self.store.update_poem, poem_id,
            config={**job["config"], "megapixels": megapixels},
        )
        return True

    async def _latest_megapixels(self, poem_id: str, fallback: float) -> float:
        """Read the clarity currently stored for the job (may change mid-run)."""
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        megapixels = (job or {}).get("config", {}).get("megapixels")
        return megapixels if megapixels else fallback

    async def reset_storyboard(self, poem_id: str) -> dict[str, Any] | None:
        """Put the storyboard back into the generating state.

        Prompts Qwen has not written yet are generated in the background;
        existing prompts and videos are kept and no video is generated.
        Returns ``None`` when the job does not exist, or ``started=False``
        while a run for this job is already active.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        sb_key = f"{poem_id}_sb"
        for key in (poem_id, sb_key):
            task = self._tasks.get(key)
            if task and not task.done():
                return {"status": "running", "started": False}
        scenes = job["scenes"]
        # Scenes without a video are waiting on their prompt again.
        for scene in scenes:
            if not (scene["status"] == "done" and scene.get("video_path")):
                scene["status"] = "pending"
        await asyncio.to_thread(
            self.store.update_poem, poem_id, scenes=scenes,
            storyboard_status="generating", storyboard_error=None,
        )
        task = asyncio.create_task(self.retry_storyboard(poem_id))
        self._tasks[sb_key] = task
        task.add_done_callback(lambda _t: self._tasks.pop(sb_key, None))
        return {"status": "generating", "started": True}

    async def retry_storyboard(self, poem_id: str) -> None:
        """Retry storyboard generation after it failed."""
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return
        try:
            # Prompts and storyboard status are persisted as they are generated.
            async for _scene in self._interpret_iter(poem_id, job["scenes"]):
                pass
        except Exception as exc:  # noqa: BLE001
            logger.warning("storyboard retry failed: %s", exc)
            await asyncio.to_thread(
                self.store.update_poem, poem_id,
                storyboard_status="failed",
                storyboard_error=str(exc)
            )

    # -- orchestration ------------------------------------------------------
    async def _run(self, poem_id: str, *, use_stored_prompts: bool = False) -> None:
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return
        scenes: list[dict] = job["scenes"]
        cfg = job["config"]
        voice = job["voice"] or self.settings.poem_voice
        work_dir = self.settings.poem_outputs_dir / poem_id
        await asyncio.to_thread(work_dir.mkdir, parents=True, exist_ok=True)
        video_paths: list[str] = []
        # ``live`` tracks the latest scene state so a failure persists it.
        live = list(scenes)
        try:
            await asyncio.to_thread(self.store.update_poem, poem_id, status="running")
            if not use_stored_prompts:
                # The punctuation split made at submit time only feeds the page;
                # the poem is re-cut from its meaning before scene 1 starts.
                live = await self._segment_storyboard(
                    poem_id, job["poem"], job["style"], live, cfg
                )
                scenes = live
            # How each scene is recited follows the final cut of the poem.
            live = await self._plan_recitation(poem_id, job["poem"], live)
            scenes = live
            # Pipeline: Qwen writes scene prompts one by one; each finished
            # prompt goes straight into video (+ voice) generation while the
            # model writes the next scene. Scenes that already have a video
            # (resume) are skipped inside the iterator.
            total = len(live)
            source = (
                _pending_scenes(live) if use_stored_prompts
                else self._interpret_iter(poem_id, live)
            )
            try:
                async for scene in source:
                    if self._stopping:
                        return
                    live[scene["index"]] = scene
                    # Clarity may be changed while the job runs: every scene
                    # starts with the setting stored at that moment.
                    cfg["megapixels"] = await self._latest_megapixels(
                        poem_id, cfg["megapixels"]
                    )
                    await self._do_scene(
                        poem_id, live, scene, work_dir, scene["index"], cfg, voice
                    )
                    scene["status"] = "done"
                    progress = (
                        sum(1 for s in live if s["status"] == "done") / total * 0.9
                    )
                    await asyncio.to_thread(
                        self.store.update_poem, poem_id, scenes=live, progress=progress
                    )
            finally:
                await source.aclose()
            scenes = live
            output = await self._assemble(poem_id, work_dir)
            await asyncio.to_thread(
                self.store.update_poem,
                poem_id,
                status="completed",
                progress=1.0,
                output=output,
                scenes=scenes,
                error=None,
            )
        except asyncio.CancelledError:
            await asyncio.to_thread(
                self.store.update_poem, poem_id,
                **await self._interrupted_fields(poem_id, live, "cancelled"),
            )
            raise
        except Exception as exc:  # noqa: BLE001 - report failure to the caller
            logger.exception("poem job %s failed", poem_id)
            fields = await self._interrupted_fields(poem_id, live, "failed", str(exc))
            if isinstance(exc, StoryboardError):
                fields.update(storyboard_status="failed", storyboard_error=str(exc))
            await asyncio.to_thread(self.store.update_poem, poem_id, **fields)

    async def _assemble(self, poem_id: str, work_dir: Path) -> dict[str, Any]:
        """Concat the scene videos and mix in the recitation; returns the output.

        Reads the scenes from the store so it always uses their latest state.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        scenes = job["scenes"]
        # A scene with a subtitle contributes its subtitled copy.
        video_paths = [p for p in map(self._scene_clip, scenes) if p]
        # The clarity may have changed mid-run, so the clips can differ in
        # size: assemble at the largest one instead of shrinking to the first.
        specs = [await self.media.probe_video_spec(p) for p in video_paths]
        w, h, fps = max(specs, key=lambda spec: spec[0] * spec[1])
        await asyncio.to_thread(self.store.update_poem, poem_id, progress=0.92)
        video_only = work_dir / "video_only.mp4"
        await self.media.concat_videos(video_paths, video_only, w, h, fps)
        # Collect TTS audio paths (skip scenes where TTS failed)
        audio_paths = [s["audio_path"] for s in scenes if s.get("audio_path")]
        if audio_paths:
            await asyncio.to_thread(self.store.update_poem, poem_id, progress=0.95)
            voice_audio = work_dir / "voice.wav"
            await self.media.concat_audio(audio_paths, voice_audio)
            final = work_dir / "final.mp4"
            await self.media.mix(video_only, voice_audio, final)
        else:
            final = video_only
        duration = await self.media.probe_duration(final)
        return {
            "filename": "final.mp4",
            "local_path": str(final),
            "size": final.stat().st_size,
            "duration": duration,
            "width": w,
            "height": h,
        }

    @staticmethod
    def _scene_clip(scene: dict) -> str | None:
        """The video file a scene contributes to the film."""
        return scene.get("subtitle_video_path") or scene.get("video_path")

    def _is_active(self, poem_id: str) -> bool:
        """Whether any background run for this job (video, storyboard, media) is active."""
        prefixes = (poem_id, f"{poem_id}_")
        return any(
            key.startswith(prefixes) and not task.done()
            for key, task in self._tasks.items()
        )

    async def synthesize_scene_audio(
        self, poem_id: str, scene_index: int
    ) -> dict[str, Any] | None:
        """Synthesize the recitation of one scene without touching its video.

        Runs in the background. When the job is already completed the final
        film is assembled again so that it contains the new recitation.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        scenes = job["scenes"]
        if scene_index < 0 or scene_index >= len(scenes):
            return None
        if self._is_active(poem_id):
            return {"status": "running", "scene_index": scene_index, "started": False}
        scenes[scene_index].update(audio_status="generating", audio_error=None)
        await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)
        key = f"{poem_id}_audio"
        task = asyncio.create_task(self._scene_audio(poem_id, scene_index))
        self._tasks[key] = task
        task.add_done_callback(lambda _t: self._tasks.pop(key, None))
        return {"status": "queued", "scene_index": scene_index, "started": True}

    async def _scene_audio(self, poem_id: str, scene_index: int) -> None:
        work_dir = self.settings.poem_outputs_dir / poem_id
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return
        voice = job["voice"] or self.settings.poem_voice
        audio_file = work_dir / f"s{scene_index}.mp3"
        try:
            # A job made before recitation planning gets its plan now.
            scenes = await self._plan_recitation(poem_id, job["poem"], job["scenes"])
            await self._synthesize(scenes[scene_index], audio_file, voice)
            duration = scenes[scene_index].get("duration")
            audio_path, tempo = await self._fit_recitation(audio_file, duration)
        except Exception as exc:  # noqa: BLE001 - reported on the scene
            logger.warning("scene %d audio synthesis failed: %s", scene_index, exc)
            fields = {"audio_status": "failed", "audio_error": str(exc), "audio_path": None}
            await self._update_scene(poem_id, scene_index, fields)
            return
        await self._update_scene(poem_id, scene_index, {
            "audio_status": "done", "audio_error": None, "audio_path": audio_path,
            "audio_updated_at": time.time(), "audio_tempo": tempo,
        })
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if job["status"] == "completed":
            # the final film has to contain the new recitation
            await self._assemble_after_edit(poem_id, scene_index, "audio_error")

    async def synthesize_all_audio(self, poem_id: str) -> dict[str, Any] | None:
        """Synthesize the recitation of every scene that has a video again.

        Runs in the background. The recitation is planned once for the whole
        poem and the final film is assembled only once after every scene is
        done, instead of once per scene like :meth:`synthesize_scene_audio`.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        scenes = job["scenes"]
        targets = [
            i for i, s in enumerate(scenes)
            if s["status"] == "done" and s.get("video_path")
        ]
        if self._is_active(poem_id):
            return {"status": "running", "started": False}
        if not targets:
            return {"status": "empty", "started": False}
        for i in targets:
            scenes[i].update(audio_status="generating", audio_error=None)
        # 语音完成后还需拼接成片，单独标记整批任务以保持前端轮询。
        scenes[targets[-1]]["audio_batch_status"] = "generating"
        await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)
        key = f"{poem_id}_audio"
        task = asyncio.create_task(self._all_audio(poem_id, targets))
        self._tasks[key] = task
        task.add_done_callback(lambda _t: self._tasks.pop(key, None))
        return {"status": "queued", "started": True, "scenes": targets}

    async def _all_audio(self, poem_id: str, scene_indices: list[int]) -> None:
        """逐镜合成语音，全部处理后统一拼接一次成片。"""
        work_dir = self.settings.poem_outputs_dir / poem_id
        failure = "批量语音合成已中断"
        try:
            job = await asyncio.to_thread(self.store.get_poem, poem_id)
            if not job:
                return
            voice = job["voice"] or self.settings.poem_voice
            # 全诗只规划一次，失败时每镜使用兜底指令。
            await self._plan_recitation(poem_id, job["poem"], job["scenes"])
            for scene_index in scene_indices:
                job = await asyncio.to_thread(self.store.get_poem, poem_id)
                if not job:
                    return
                scene = job["scenes"][scene_index]
                audio_file = work_dir / f"s{scene_index}.mp3"
                try:
                    await self._synthesize(scene, audio_file, voice)
                    audio_path, tempo = await self._fit_recitation(
                        audio_file, scene.get("duration")
                    )
                except Exception as exc:  # noqa: BLE001 - 逐镜报告失败并继续
                    logger.warning("scene %d audio synthesis failed: %s", scene_index, exc)
                    await self._update_scene(poem_id, scene_index, {
                        "audio_status": "failed", "audio_error": str(exc),
                        "audio_path": None,
                    })
                    continue
                await self._update_scene(poem_id, scene_index, {
                    "audio_status": "done", "audio_error": None, "audio_path": audio_path,
                    "audio_updated_at": time.time(), "audio_tempo": tempo,
                })
            await self._update_scene(poem_id, scene_indices[-1], {
                "audio_batch_status": "assembling",
            })
            await self._assemble_after_edit(poem_id, scene_indices[-1], "audio_error")
        except Exception as exc:  # noqa: BLE001 - 批量任务异常也需恢复界面状态
            failure = f"批量语音合成失败：{exc}"
            logger.exception("poem job %s batch audio failed", poem_id)
        finally:
            # 取消或异常时，不让未处理的分镜一直显示合成中。
            job = await asyncio.to_thread(self.store.get_poem, poem_id)
            if job:
                scenes = job["scenes"]
                for i in scene_indices:
                    if scenes[i].get("audio_status") == "generating":
                        scenes[i].update(audio_status="failed", audio_error=failure)
                scenes[scene_indices[-1]]["audio_batch_status"] = None
                await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)

    async def _assemble_after_edit(
        self, poem_id: str, scene_index: int, error_field: str
    ) -> None:
        """Assemble a completed film again so it contains a scene's new media.

        When that fails the scene reports it in ``error_field`` instead of
        silently leaving the film out of date.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if job["status"] != "completed":
            return
        try:
            output = await self._assemble(
                poem_id, self.settings.poem_outputs_dir / poem_id
            )
        except Exception as exc:  # noqa: BLE001 - reported on the scene
            logger.exception("poem job %s re-assembly failed", poem_id)
            await self._update_scene(
                poem_id, scene_index,
                {error_field: f"成片重新拼接失败：{exc}"},
            )
            return
        await asyncio.to_thread(
            self.store.update_poem, poem_id, output=output, progress=1.0
        )

    async def _synthesize(self, scene: dict, audio_file: Path, voice: str | None) -> Path:
        """Recite one scene with Qwen-Audio-TTS.

        Uses the instruction and emotion Qwen wrote for the scene, or the
        configured instruction when the scene has none (or only one written
        in an older recitation style).
        """
        directed = _directed(scene)
        return await tts.synthesize(
            scene["text"],
            audio_file,
            voice=voice,
            api_key=self.settings.qwen_api_key,
            model=self.settings.qwen_tts_model,
            endpoint=self.settings.qwen_tts_endpoint,
            instruction=(
                (directed and scene.get("recite_instruction"))
                or self.settings.poem_tts_instruction
            ),
            emotion=(directed and scene.get("recite_emotion")) or None,
        )

    async def _plan_recitation(
        self, poem_id: str, poem: str, scenes: list[dict]
    ) -> list[dict]:
        """Let Qwen write how every scene is recited, reading the whole poem.

        Scenes are synthesized one by one; without a plan every line gets the
        same generic instruction and the recitation sounds flat. The plan is
        stored on the scenes, so it is written once per cut (a re-cut drops it
        together with the old scenes, an edited line drops its own). Scenes
        that already have a plan keep it, so their recitation stays as heard;
        a plan written in an older recitation style is written again.
        A failed plan falls back to the configured instruction and never holds
        up the film.
        """
        settings = self.settings
        if not (
            settings.poem_recitation_llm and settings.poem_use_llm
            and settings.qwen_api_key
        ):
            return scenes
        if not scenes or all(_directed(s) for s in scenes):
            return scenes
        plan = await self._recitations(poem, scenes)
        if not plan:
            logger.warning("recitation planning failed; using the default instruction")
            return scenes
        for scene, recitation in zip(scenes, plan):
            if _directed(scene):
                continue
            scene["recite_instruction"] = recitation.instruction
            scene["recite_emotion"] = recitation.emotion
            scene["recite_style"] = llm.RECITATION_STYLE
        await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)
        return scenes

    async def _recitations(
        self, poem: str, scenes: list[dict]
    ) -> list[llm.Recitation]:
        """Plan the recitation of every scene; ``[]`` after 2 failed attempts."""
        texts = [s["text"] for s in scenes]
        # The real clip length once a video exists, else the planned one.
        durations = [
            float(s.get("duration") or estimate_duration(s["text"])) for s in scenes
        ]
        fn = self._recite or llm.generate_recitations
        for attempt in range(2):
            try:
                return await fn(
                    poem,
                    texts,
                    durations=durations,
                    api_key=self.settings.qwen_api_key,
                    base_url=self.settings.qwen_base_url,
                    model=self.settings.qwen_model,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Recitation planning attempt %d/2 failed: %s", attempt + 1, exc
                )
                if attempt < 1:
                    await asyncio.sleep(1.0)
        return []

    async def _fit_recitation(
        self, raw: Path, duration: float | None
    ) -> tuple[str, float]:
        """Align a recitation with its scene video; returns (path, tempo).

        The raw synthesis stays next to the aligned copy, which is the file the
        film and the page use.
        """
        if not duration:
            return str(raw), 1.0
        fitted = raw.with_suffix(".wav")
        tempo = await self.media.fit_audio(raw, duration, fitted)
        if tempo > 1.05:
            logger.info("recitation sped up %.2fx to fit %.1fs", tempo, duration)
        return str(fitted), tempo

    async def _update_scene(
        self, poem_id: str, scene_index: int, fields: dict[str, Any]
    ) -> None:
        """Persist the state of one scene on top of the latest scene data."""
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return
        job["scenes"][scene_index].update(fields)
        await asyncio.to_thread(
            self.store.update_poem, poem_id, scenes=job["scenes"]
        )

    async def set_scene_subtitle(
        self, poem_id: str, scene_index: int, enabled: bool
    ) -> dict[str, Any] | None:
        """Burn the poem line of one scene into its video, or remove it again.

        The subtitled clip is a separate copy next to the original one, so the
        subtitle can be removed at any time. Runs in the background; when the
        job is already completed the final film is assembled again.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        scenes = job["scenes"]
        if scene_index < 0 or scene_index >= len(scenes):
            return None
        scene = scenes[scene_index]
        if self._is_active(poem_id):
            return {"status": "running", "scene_index": scene_index, "started": False}
        if enabled and not scene.get("video_path"):
            return {"status": "empty", "scene_index": scene_index, "started": False}
        if not enabled and not scene.get("subtitle_video_path"):
            return {"status": "unchanged", "scene_index": scene_index, "started": False}
        scene.update(subtitle_status="generating", subtitle_error=None)
        await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)
        key = f"{poem_id}_subtitle"
        task = asyncio.create_task(
            self._scene_subtitle(poem_id, scene_index, enabled)
        )
        self._tasks[key] = task
        task.add_done_callback(lambda _t: self._tasks.pop(key, None))
        return {"status": "queued", "scene_index": scene_index, "started": True}

    async def _scene_subtitle(
        self, poem_id: str, scene_index: int, enabled: bool
    ) -> None:
        work_dir = self.settings.poem_outputs_dir / poem_id
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return
        scene = job["scenes"][scene_index]
        try:
            if not enabled:
                await asyncio.to_thread(
                    Path(scene["subtitle_video_path"]).unlink, missing_ok=True
                )
                fields: dict[str, Any] = {
                    "subtitle_video_path": None, "subtitle_error": None,
                }
            else:
                # The subtitled copy is rebuilt from the original clip every
                # time, so a clip that was generated again is never stale.
                out = await self.media.burn_subtitle(
                    scene["video_path"], scene["text"],
                    work_dir / f"s{scene_index}.subtitled.mp4",
                    self.settings.subtitle_fonts,
                )
                fields = {"subtitle_video_path": out, "subtitle_error": None}
        except Exception as exc:  # noqa: BLE001 - reported on the scene
            logger.warning("scene %d subtitle failed: %s", scene_index, exc)
            await self._update_scene(poem_id, scene_index, {
                "subtitle_status": "failed", "subtitle_error": str(exc),
                "subtitle_video_path": None,
            })
            return
        await self._update_scene(poem_id, scene_index, {
            **fields, "subtitle_status": "done", "subtitle_updated_at": time.time(),
        })
        await self._assemble_after_edit(poem_id, scene_index, "subtitle_error")

    async def set_all_subtitles(
        self, poem_id: str, enabled: bool
    ) -> dict[str, Any] | None:
        """Burn subtitles into (or remove them from) every scene at once.

        Runs in the background. Each scene is processed in order, but the
        final film is re-assembled only once after every scene is done —
        instead of once per scene like :meth:`set_scene_subtitle`.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        scenes = job["scenes"]
        if not any(s.get("video_path") for s in scenes):
            return {"status": "empty", "started": False}
        if self._is_active(poem_id):
            return {"status": "running", "started": False}
        if enabled:
            # Only scenes that have a video but no subtitle yet.
            targets = [
                i for i, s in enumerate(scenes)
                if s.get("video_path") and not s.get("subtitle_video_path")
            ]
        else:
            targets = [
                i for i, s in enumerate(scenes) if s.get("subtitle_video_path")
            ]
        if not targets:
            return {"status": "unchanged", "started": False}
        for i in targets:
            scenes[i].update(subtitle_status="generating", subtitle_error=None)
        await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)
        key = f"{poem_id}_subtitle"
        task = asyncio.create_task(self._all_subtitles(poem_id, targets, enabled))
        self._tasks[key] = task
        task.add_done_callback(lambda _t: self._tasks.pop(key, None))
        return {"status": "queued", "started": True, "scenes": targets}

    async def _all_subtitles(
        self, poem_id: str, scene_indices: list[int], enabled: bool
    ) -> None:
        """Process subtitles for multiple scenes, then re-assemble once."""
        work_dir = self.settings.poem_outputs_dir / poem_id
        for scene_index in scene_indices:
            job = await asyncio.to_thread(self.store.get_poem, poem_id)
            if not job:
                return
            scene = job["scenes"][scene_index]
            try:
                if not enabled:
                    await asyncio.to_thread(
                        Path(scene["subtitle_video_path"]).unlink, missing_ok=True
                    )
                    fields: dict[str, Any] = {
                        "subtitle_video_path": None, "subtitle_error": None,
                    }
                else:
                    out = await self.media.burn_subtitle(
                        scene["video_path"], scene["text"],
                        work_dir / f"s{scene_index}.subtitled.mp4",
                        self.settings.subtitle_fonts,
                    )
                    fields = {"subtitle_video_path": out, "subtitle_error": None}
            except Exception as exc:  # noqa: BLE001 - reported on the scene
                logger.warning("scene %d subtitle failed: %s", scene_index, exc)
                await self._update_scene(poem_id, scene_index, {
                    "subtitle_status": "failed", "subtitle_error": str(exc),
                    "subtitle_video_path": None,
                })
                continue
            await self._update_scene(poem_id, scene_index, {
                **fields, "subtitle_status": "done",
                "subtitle_updated_at": time.time(),
            })
        # Re-assemble once after all scenes are processed (the last scene's
        # index is used only for error-reporting context).
        await self._assemble_after_edit(
            poem_id, scene_indices[-1], "subtitle_error"
        )

    async def reassemble(self, poem_id: str) -> dict[str, Any] | None:
        """Assemble the final film again from the latest scene videos and recitations.

        Runs in the background. A job that was not completed keeps its status
        afterwards so that it can still be resumed.
        """
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if not job:
            return None
        if self._is_active(poem_id):
            return {"status": "running", "started": False}
        if not any(s.get("video_path") for s in job["scenes"]):
            return {"status": "empty", "started": False}
        await asyncio.to_thread(
            self.store.update_poem, poem_id, status="running", progress=0.9, error=None
        )
        key = f"{poem_id}_assemble"
        task = asyncio.create_task(self._reassemble(poem_id, job["status"]))
        self._tasks[key] = task
        task.add_done_callback(lambda _t: self._tasks.pop(key, None))
        return {"status": "queued", "started": True}

    async def _reassemble(self, poem_id: str, previous_status: str) -> None:
        try:
            output = await self._assemble(
                poem_id, self.settings.poem_outputs_dir / poem_id
            )
        except Exception as exc:  # noqa: BLE001 - reported on the job
            logger.exception("poem job %s re-assembly failed", poem_id)
            await asyncio.to_thread(
                self.store.update_poem, poem_id,
                status="completed" if previous_status == "completed" else previous_status,
                error=f"成片重新合成失败：{exc}",
            )
            return
        await asyncio.to_thread(
            self.store.update_poem, poem_id, output=output, progress=1.0, error=None,
            status="completed" if previous_status == "completed" else previous_status,
        )

    async def _interrupted_fields(
        self, poem_id: str, scenes: list[dict], status: str, error: str | None = None
    ) -> dict[str, Any]:
        """Fields that persist a run which stopped before it finished.

        A scene whose video was being generated is waiting again, and a
        storyboard that was still being written must not stay "generating"
        (nothing is running), otherwise the UI keeps showing progress that
        will never advance.
        """
        for scene in scenes:
            if scene["status"] == "generating":
                scene["status"] = "pending"
        fields: dict[str, Any] = {"status": status, "scenes": scenes}
        if error is not None:
            fields["error"] = error
        job = await asyncio.to_thread(self.store.get_poem, poem_id)
        if (job or {}).get("storyboard_status") == "generating":
            fields.update(
                storyboard_status="failed",
                storyboard_error="任务已中断，部分分镜的提示词尚未生成",
            )
        return fields

    async def _segment_storyboard(
        self,
        poem_id: str,
        poem: str,
        style: str,
        scenes: list[dict],
        cfg: dict,
    ) -> list[dict]:
        """Re-cut the poem into semantic scenes with Qwen before scene 1 starts.

        Splitting on punctuation is only a placeholder; here the model reads
        the whole poem and decides the cuts itself, following the poem's
        meaning and a length one clip can carry. A job that already has prompts
        or videos (a resume) is never re-cut, and a failed segmentation keeps
        the punctuation split so the film can still be generated.
        """
        if cfg.get("segmented") or not self.settings.poem_use_llm:
            return scenes
        if not self.settings.qwen_api_key:
            return scenes
        if any(s.get("video_path") or s.get("style") for s in scenes):
            return scenes
        limit = int(cfg.get("max_scenes") or self.settings.poem_max_scenes)
        await asyncio.to_thread(
            self.store.update_poem, poem_id,
            storyboard_status="generating", storyboard_error=None,
        )
        segments = await self._poem_segments(poem, limit)
        if not segments:
            logger.warning("semantic segmentation failed; keeping punctuation split")
            return scenes
        cfg["segmented"] = True
        if segments == [s["text"] for s in scenes]:
            await asyncio.to_thread(
                self.store.update_poem, poem_id, config={**cfg}
            )
            return scenes
        logger.info("storyboard re-cut into %d semantic scenes", len(segments))
        new_scenes = self._scenes_from_lines(segments, style)
        # Persist right away so the page shows the new cut while prompts stream in.
        await asyncio.to_thread(
            self.store.update_poem, poem_id, scenes=new_scenes, config={**cfg}
        )
        return new_scenes

    async def _poem_segments(self, poem: str, limit: int) -> list[str]:
        """Cut the poem into semantic scenes; ``[]`` after 3 failed attempts."""
        for attempt in range(3):
            try:
                if self._segment:
                    return await self._segment(
                        poem,
                        api_key=self.settings.qwen_api_key,
                        base_url=self.settings.qwen_base_url,
                        model=self.settings.qwen_model,
                        max_segments=limit,
                    )
                return await llm.segment_poem(
                    poem,
                    api_key=self.settings.qwen_api_key,
                    base_url=self.settings.qwen_base_url,
                    model=self.settings.qwen_model,
                    max_segments=limit,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Poem segmentation attempt %d/3 failed: %s", attempt + 1, exc
                )
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
        return []

    async def _interpret_iter(self, poem_id: str, scenes: list[dict]):
        """Yield scenes one at a time as each prompt becomes ready.

        Qwen writes scene prompts sequentially. Every finished prompt is
        persisted immediately (the frontend shows it in real time) and yielded
        right away so video generation can start without waiting for the whole
        storyboard. Prompt generation failure is fatal: the job fails instead
        of silently falling back to template prompts (only an explicit
        ``POEM_USE_LLM=false`` opts into template prompts). On resume, scenes
        that already have a video are skipped and scenes whose prompt Qwen
        already wrote are reused without calling the model again.
        """
        await asyncio.to_thread(
            self.store.update_poem, poem_id,
            storyboard_status="generating", storyboard_error=None
        )
        if not self.settings.poem_use_llm:
            logger.info("POEM_USE_LLM disabled; using template prompts")
            for scene in scenes:
                yield scene
            await asyncio.to_thread(
                self.store.update_poem, poem_id, storyboard_status="done"
            )
            return
        if not self.settings.qwen_api_key:
            raise StoryboardError(
                "DASHSCOPE_API_KEY not configured: cannot generate scene "
                "prompts (set the key, or POEM_USE_LLM=false to use templates)"
            )

        logger.info("Generating prompts for %d scenes...", len(scenes))
        updated: list[dict] = []
        for i, scene in enumerate(scenes):
            # Resume support: a scene that already has its video is finished,
            # and a scene whose prompt Qwen already wrote is reused as-is.
            if scene["status"] == "done" and scene.get("video_path"):
                updated.append(scene)
                continue
            updated.append(scene)
            if "style" in scene and scene.get("prompt"):
                yield scene
                continue
            logger.info("Scene %d/%d: %s", i + 1, len(scenes), scene["text"][:50])
            prompt = await self._scene_prompt(scene["text"])
            if not prompt:
                raise StoryboardError(
                    f"scene {i + 1} prompt generation failed after 3 attempts"
                )
            new_scene = dict(scene)
            new_scene["prompt"] = prompt
            new_scene["style"] = "3D现代动画"
            logger.info("Scene %d: generated prompt (%d chars)", i + 1, len(prompt))
            updated[-1] = new_scene
            # Persist each prompt as soon as it is generated so the frontend
            # can display it in real time.
            merged = updated + scenes[len(updated):]
            await asyncio.to_thread(
                self.store.update_poem, poem_id, scenes=merged
            )
            yield new_scene
        await asyncio.to_thread(
            self.store.update_poem, poem_id, storyboard_status="done"
        )

    async def _scene_prompt(self, text: str) -> str | None:
        """Generate one scene's prompt via Qwen; ``None`` after 3 failed attempts."""
        for attempt in range(3):
            try:
                if self._llm:
                    return await self._llm(
                        text,
                        api_key=self.settings.qwen_api_key,
                        base_url=self.settings.qwen_base_url,
                        model=self.settings.qwen_model,
                    )
                return await llm.generate_scene_prompt(
                    text,
                    api_key=self.settings.qwen_api_key,
                    base_url=self.settings.qwen_base_url,
                    model=self.settings.qwen_model,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Scene prompt attempt %d/3 failed: %s", attempt + 1, exc)
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
        return None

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
        scene["status"] = "generating"
        await asyncio.to_thread(self.store.update_poem, poem_id, scenes=scenes)
        full_prompt = scene["prompt"]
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
        video_path, actual, used_mp = await self._gen_scene(params, cfg["megapixels"], i)
        scene["video_path"] = video_path
        scene["duration"] = actual
        # Remember the clarity this scene was really generated with, so the UI
        # can show it (a retry may have lowered it).
        scene["megapixels"] = used_mp
        try:
            w, h, _fps = await self.media.probe_video_spec(video_path)
            scene["resolution"] = [w, h]
        except Exception as exc:  # noqa: BLE001 - only informational
            logger.warning("scene %d resolution probe failed: %s", i, exc)
        # Generate TTS audio for this scene
        try:
            audio_file = work_dir / f"s{i}.mp3"
            await self._synthesize(scene, audio_file, voice)
            scene["audio_path"], scene["audio_tempo"] = await self._fit_recitation(
                audio_file, scene["duration"]
            )
            scene["audio_status"] = "done"
            scene["audio_error"] = None
            scene["audio_updated_at"] = time.time()
        except Exception as exc:  # noqa: BLE001 - TTS failure is non-fatal
            logger.warning("scene %d TTS failed: %s", i, exc)
            scene.update(audio_path=None, audio_status="failed", audio_error=str(exc))

    async def _gen_scene(
        self, params: dict, megapixels: float, i: int
    ) -> tuple[str, float, float]:
        """Generate one scene video; returns (path, duration, megapixels used)."""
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
                return video_path, actual, p["megapixels"]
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