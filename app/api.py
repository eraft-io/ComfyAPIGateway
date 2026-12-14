"""FastAPI gateway exposing video-generation APIs over ComfyUI (t2v + i2v)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from .comfyui import ComfyUIClient, ComfyUIError
from .config import Settings
from .jobs import JobManager
from .media import MediaTools
from .poem import VOICE_OPTIONS
from .poem_jobs import PoemJobManager
from .provider import WorkflowProvider
from .store import JobStore
from .workflow import BindingError, WorkflowError

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workflow: str = Field("t2v", description="Workflow name: 't2v' or 'i2v'")
    prompt: str | None = Field(None, description="Positive prompt text")
    duration: float | None = Field(None, gt=0, description="Video duration in seconds")
    seed: int | None = Field(None, ge=0, description="Noise seed")
    width: int | None = Field(None, gt=0)
    height: int | None = Field(None, gt=0)
    aspect_ratio: str | None = Field(None, description="e.g. '16:9 (Widescreen)'")
    megapixels: float | None = Field(None, gt=0)
    turbo_mode: bool | None = Field(None, description="Enable lightning/turbo LoRA")
    turbo_steps: int | None = Field(None, gt=0)
    base_steps: int | None = Field(None, gt=0)
    fps: int | None = Field(None, gt=0)
    filename_prefix: str | None = None
    image: str | None = Field(None, description="i2v: image already uploaded to ComfyUI")
    image_url: str | None = Field(None, description="i2v: fetch reference image from URL")
    image_base64: str | None = Field(None, description="i2v: base64-encoded reference image")
    webhook_url: str | None = Field(None, description="Called when the job finishes")

    def to_params(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        for key in ("webhook_url", "workflow", "image_url", "image_base64"):
            data.pop(key, None)
        return data


class PoemRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    poem: str = Field(..., min_length=1, description="古诗词全文")
    title: str | None = Field(None, description="标题（可选）")
    voice: str | None = Field(None, description="朗读声线，如 male-warm，或中文描述")
    style: str = Field("free", description="画面风格，默认 free（由模型按诗意自由发挥）；可选 ink 等国风模板")
    aspect_ratio: str = Field("16:9 (Widescreen)")
    megapixels: float = Field(0.1, gt=0)
    max_scenes: int | None = Field(
        None, gt=0, le=32,
        description="分镜数上限；不传则按诗长度自动（8~32）",
    )


class PoemClarityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # 0.1 is the floor of the workflow's ResolutionSelector node.
    megapixels: float = Field(..., ge=0.1, le=16.0, description="视频清晰度（百万像素）")


class Services:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = ComfyUIClient(settings.comfyui_url, settings.client_id)
        self.provider = WorkflowProvider(settings, self.client)
        self.store = JobStore(settings.db_path)
        self.jobs = JobManager(settings, self.client, self.provider, self.store)
        self.media = MediaTools(settings.ffmpeg_bin, settings.ffprobe_bin)
        self.poem_jobs = PoemJobManager(settings, self.jobs, self.store, self.media)


async def _resolve_image(request: VideoRequest) -> tuple[bytes | None, str | None]:
    if request.image_base64:
        try:
            data = base64.b64decode(request.image_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="invalid image_base64") from exc
        return data, "input.png"
    if request.image_url:
        try:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as http:
                resp = await http.get(request.image_url)
                resp.raise_for_status()
                data = resp.content
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=400, detail=f"image_url fetch failed: {exc}") from exc
        name = os.path.basename(urlparse(request.image_url).path) or "input.png"
        return data, name
    return None, None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.load()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))
    services = Services(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        settings.poem_outputs_dir.mkdir(parents=True, exist_ok=True)
        await services.jobs.start()
        try:
            await services.provider.get("t2v")
        except Exception as exc:  # noqa: BLE001 - start even if ComfyUI is down
            logger.warning("initial workflow compile failed: %s", exc)
        yield
        await services.poem_jobs.aclose()
        await services.jobs.aclose()
        await services.client.aclose()
        services.store.close()

    app = FastAPI(title="ComfyAPIGateway", version="0.1.0", lifespan=lifespan)
    app.state.services = services
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    async def require_key(x_api_key: str | None = Header(None)) -> None:
        if not settings.api_keys:
            return
        if x_api_key not in settings.api_keys:
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    def svc() -> Services:
        return app.state.services

    # -- health / workflow --------------------------------------------------
    @app.get("/health")
    async def health() -> dict:
        s = svc()
        try:
            await s.client.system_stats()
            upstream = "ok"
        except ComfyUIError as exc:
            upstream = f"unreachable: {exc}"
        return {"status": "ok", "comfyui": upstream, "workflow_error": s.provider.last_error}

    @app.get("/v1/workflows", dependencies=[Depends(require_key)])
    async def list_workflows() -> dict:
        return {"workflows": svc().provider.names}

    @app.get("/v1/workflow", dependencies=[Depends(require_key)])
    async def describe_workflow(name: str = Query("t2v")) -> dict:
        try:
            return await svc().provider.describe(name)
        except (WorkflowError, ComfyUIError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/v1/workflow/refresh", dependencies=[Depends(require_key)])
    async def refresh_workflow(name: str = Query("t2v")) -> dict:
        try:
            return await _refresh(svc(), name)
        except (WorkflowError, ComfyUIError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def _refresh(s: Services, name: str) -> dict:
        compiled = await s.provider.get(name, force=True)
        info = compiled.describe(s.provider._aspect_ratios.get(name, []))
        info["name"] = name
        return info

    # -- jobs ---------------------------------------------------------------
    @app.post("/v1/videos", status_code=202, dependencies=[Depends(require_key)])
    async def create_video(request: VideoRequest) -> dict:
        image_bytes, image_filename = await _resolve_image(request)
        try:
            return await svc().jobs.submit(
                request.to_params(),
                request.webhook_url,
                workflow=request.workflow,
                image_bytes=image_bytes,
                image_filename=image_filename,
            )
        except BindingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (WorkflowError, ComfyUIError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/v1/images-to-video", status_code=202, dependencies=[Depends(require_key)])
    async def create_image_to_video(
        image: UploadFile = File(..., description="Reference image file"),
        prompt: str | None = Form(None),
        duration: float | None = Form(None),
        seed: int | None = Form(None),
        width: int | None = Form(None),
        height: int | None = Form(None),
        aspect_ratio: str | None = Form(None),
        megapixels: float | None = Form(None),
        turbo_mode: bool | None = Form(None),
        turbo_steps: int | None = Form(None),
        base_steps: int | None = Form(None),
        fps: int | None = Form(None),
        filename_prefix: str | None = Form(None),
        webhook_url: str | None = Form(None),
    ) -> dict:
        data = await image.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty image file")
        fields = {
            "prompt": prompt,
            "duration": duration,
            "seed": seed,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
            "megapixels": megapixels,
            "turbo_mode": turbo_mode,
            "turbo_steps": turbo_steps,
            "base_steps": base_steps,
            "fps": fps,
            "filename_prefix": filename_prefix,
        }
        params = {key: value for key, value in fields.items() if value is not None}
        try:
            return await svc().jobs.submit(
                params,
                webhook_url,
                workflow="i2v",
                image_bytes=data,
                image_filename=image.filename or "input.png",
            )
        except BindingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (WorkflowError, ComfyUIError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/v1/jobs", dependencies=[Depends(require_key)])
    async def list_jobs(
        limit: int = Query(50, ge=1, le=500), status: str | None = None
    ) -> dict:
        jobs = await asyncio.to_thread(svc().store.list, limit, status)
        return {"jobs": jobs}

    @app.get("/v1/jobs/{job_id}", dependencies=[Depends(require_key)])
    async def get_job(job_id: str) -> dict:
        job = await asyncio.to_thread(svc().store.get, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.post("/v1/jobs/{job_id}/cancel", dependencies=[Depends(require_key)])
    async def cancel_job(job_id: str) -> dict:
        job = await svc().jobs.cancel(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.get("/v1/jobs/{job_id}/outputs/{filename}", dependencies=[Depends(require_key)])
    async def get_output(job_id: str, filename: str) -> FileResponse:
        job = await asyncio.to_thread(svc().store.get, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="job not found")
        for output in job["outputs"]:
            if Path(output["local_path"]).name == filename:
                path = Path(output["local_path"])
                if path.is_file():
                    return FileResponse(str(path), filename=filename)
        raise HTTPException(status_code=404, detail="output not found")

    # -- poem video app -----------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        page = STATIC_DIR / "index.html"
        if page.is_file():
            return HTMLResponse(page.read_text("utf-8"))
        return HTMLResponse("<h1>ComfyAPIGateway</h1><p>UI missing.</p>", status_code=200)

    @app.get("/v1/poem-voices", dependencies=[Depends(require_key)])
    async def poem_voices() -> dict:
        return {
            "default": svc().settings.poem_voice,
            "voices": [{"value": v, "label": label} for v, label, _desc in VOICE_OPTIONS],
        }

    @app.post("/v1/poem-video", status_code=202, dependencies=[Depends(require_key)])
    async def create_poem_video(request: PoemRequest) -> dict:
        try:
            return await svc().poem_jobs.submit(
                request.poem,
                title=request.title,
                voice=request.voice,
                style=request.style,
                aspect_ratio=request.aspect_ratio,
                megapixels=request.megapixels,
                max_scenes=request.max_scenes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/poem-jobs", dependencies=[Depends(require_key)])
    async def list_poem_jobs(
        limit: int = Query(50, ge=1, le=500), status: str | None = None
    ) -> dict:
        jobs = await asyncio.to_thread(svc().store.list_poem, limit, status)
        return {"jobs": jobs}

    @app.get("/v1/poem-jobs/{poem_id}", dependencies=[Depends(require_key)])
    async def get_poem_job(poem_id: str) -> dict:
        job = await asyncio.to_thread(svc().store.get_poem, poem_id)
        if not job:
            raise HTTPException(status_code=404, detail="poem job not found")
        return job

    @app.post("/v1/poem-jobs/{poem_id}/cancel", dependencies=[Depends(require_key)])
    async def cancel_poem_job(poem_id: str) -> dict:
        job = await svc().poem_jobs.cancel(poem_id)
        if not job:
            raise HTTPException(status_code=404, detail="poem job not found")
        return job

    @app.delete("/v1/poem-jobs/{poem_id}", dependencies=[Depends(require_key)])
    async def delete_poem_job(poem_id: str) -> dict:
        deleted = await svc().poem_jobs.delete(poem_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="poem job not found")
        return {"deleted": poem_id}

    @app.get("/v1/poem-jobs/{poem_id}/video", dependencies=[Depends(require_key)])
    async def get_poem_video(poem_id: str) -> FileResponse:
        job = await asyncio.to_thread(svc().store.get_poem, poem_id)
        if not job or not job.get("output"):
            raise HTTPException(status_code=404, detail="video not ready")
        path = Path(job["output"]["local_path"])
        if not path.is_file():
            raise HTTPException(status_code=404, detail="video file missing")
        return FileResponse(str(path), media_type="video/mp4", filename=f"{poem_id}.mp4")

    @app.get(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}/video",
        dependencies=[Depends(require_key)],
    )
    async def get_poem_scene_video(poem_id: str, scene_index: int) -> FileResponse:
        job = await asyncio.to_thread(svc().store.get_poem, poem_id)
        if not job:
            raise HTTPException(status_code=404, detail="poem job not found")
        scenes = job.get("scenes", [])
        if scene_index < 0 or scene_index >= len(scenes):
            raise HTTPException(status_code=404, detail="scene not found")
        scene = scenes[scene_index]
        # a subtitled scene is shown with its subtitle
        video_path = scene.get("subtitle_video_path") or scene.get("video_path")
        if not video_path:
            raise HTTPException(status_code=404, detail="video not ready")
        path = Path(video_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="video file missing")
        # a regenerated clip lives at the same URL: never let the browser cache it
        return FileResponse(
            str(path),
            media_type="video/mp4",
            filename=f"s{scene_index}.mp4",
            headers={"Cache-Control": "no-store"},
        )

    async def _subtitle_result(result: dict | None) -> dict:
        """Turn the result of a subtitle change into a response or an HTTP error."""
        if result is None:
            raise HTTPException(status_code=404, detail="poem job or scene not found")
        details = {"running": "job is already running", "empty": "no scene video yet"}
        if not result["started"] and result["status"] in details:
            raise HTTPException(status_code=409, detail=details[result["status"]])
        return result

    @app.get(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}/audio",
        dependencies=[Depends(require_key)],
    )
    async def get_poem_scene_audio(poem_id: str, scene_index: int) -> FileResponse:
        job = await asyncio.to_thread(svc().store.get_poem, poem_id)
        if not job:
            raise HTTPException(status_code=404, detail="poem job not found")
        scenes = job.get("scenes", [])
        if scene_index < 0 or scene_index >= len(scenes):
            raise HTTPException(status_code=404, detail="scene not found")
        scene = scenes[scene_index]
        audio_path = scene.get("audio_path")
        if not audio_path:
            raise HTTPException(status_code=404, detail="audio not ready")
        path = Path(audio_path)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="audio file missing")
        # a re-synthesized recitation lives at the same URL: never cache it
        audio_type = "audio/wav" if path.suffix.lower() == ".wav" else "audio/mpeg"
        return FileResponse(
            str(path),
            media_type=audio_type,
            filename=f"s{scene_index}{path.suffix.lower()}",
            headers={"Cache-Control": "no-store"},
        )

    @app.patch(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}",
        dependencies=[Depends(require_key)],
    )
    async def update_poem_scene(
        poem_id: str, scene_index: int, scene_update: dict
    ) -> dict:
        """Update a scene's prompt (and optionally regenerate it)."""
        job = await asyncio.to_thread(svc().store.get_poem, poem_id)
        if not job:
            raise HTTPException(status_code=404, detail="poem job not found")
        scenes = job.get("scenes", [])
        if scene_index < 0 or scene_index >= len(scenes):
            raise HTTPException(status_code=404, detail="scene not found")
        scene = scenes[scene_index]
        if "text" in scene_update and scene_update["text"] != scene.get("text"):
            # the recitation was directed for the old text: plan it again
            scene.pop("recite_instruction", None)
            scene.pop("recite_emotion", None)
            scene.pop("recite_style", None)
        # Update allowed fields
        for field in ("prompt", "style", "text"):
            if field in scene_update:
                scene[field] = scene_update[field]
        await asyncio.to_thread(svc().store.update_poem, poem_id, scenes=scenes)
        return {"scene": scene, "index": scene_index}

    @app.post(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}/regenerate",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def regenerate_poem_scene(poem_id: str, scene_index: int) -> dict:
        """Regenerate a specific scene with its stored prompt."""
        result = await svc().poem_jobs.regenerate_scene(poem_id, scene_index)
        if result is None:
            raise HTTPException(status_code=404, detail="poem job or scene not found")
        return result

    @app.post(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}/audio",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def synthesize_poem_scene_audio(poem_id: str, scene_index: int) -> dict:
        """Synthesize the recitation of one scene without regenerating its video."""
        result = await svc().poem_jobs.synthesize_scene_audio(poem_id, scene_index)
        if result is None:
            raise HTTPException(status_code=404, detail="poem job or scene not found")
        if not result["started"]:
            raise HTTPException(status_code=409, detail="job is already running")
        return result

    @app.post(
        "/v1/poem-jobs/{poem_id}/audio",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def synthesize_all_poem_audio(poem_id: str) -> dict:
        """Synthesize the recitation of every scene that has a video again."""
        result = await svc().poem_jobs.synthesize_all_audio(poem_id)
        if result is None:
            raise HTTPException(status_code=404, detail="poem job not found")
        if not result["started"]:
            raise HTTPException(
                status_code=409,
                detail="job is already running" if result["status"] == "running" else "no scene video yet",
            )
        return result

    @app.post(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}/subtitle",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def add_poem_scene_subtitle(poem_id: str, scene_index: int) -> dict:
        """Burn the poem line of one scene into its video."""
        return await _subtitle_result(
            await svc().poem_jobs.set_scene_subtitle(poem_id, scene_index, True)
        )

    @app.delete(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}/subtitle",
        dependencies=[Depends(require_key)],
    )
    async def remove_poem_scene_subtitle(poem_id: str, scene_index: int) -> dict:
        """Go back to the scene video without a subtitle."""
        return await _subtitle_result(
            await svc().poem_jobs.set_scene_subtitle(poem_id, scene_index, False)
        )

    @app.post(
        "/v1/poem-jobs/{poem_id}/subtitles",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def add_all_subtitles(poem_id: str) -> dict:
        """Burn subtitles into every scene at once."""
        return await _subtitle_result(
            await svc().poem_jobs.set_all_subtitles(poem_id, True)
        )

    @app.delete(
        "/v1/poem-jobs/{poem_id}/subtitles",
        dependencies=[Depends(require_key)],
    )
    async def remove_all_subtitles(poem_id: str) -> dict:
        """Remove subtitles from every scene at once."""
        return await _subtitle_result(
            await svc().poem_jobs.set_all_subtitles(poem_id, False)
        )

    @app.post(
        "/v1/poem-jobs/{poem_id}/reassemble",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def reassemble_poem_video(poem_id: str) -> dict:
        """Assemble the final film again from the latest scene videos and audio."""
        result = await svc().poem_jobs.reassemble(poem_id)
        if result is None:
            raise HTTPException(status_code=404, detail="poem job not found")
        if not result["started"]:
            raise HTTPException(
                status_code=409,
                detail="job is already running" if result["status"] == "running" else "no scene video yet",
            )
        return result

    @app.patch(
        "/v1/poem-jobs/{poem_id}/config",
        dependencies=[Depends(require_key)],
    )
    async def update_poem_config(poem_id: str, request: PoemClarityRequest) -> dict:
        """Change the video clarity of a job, also while it is running.

        Takes effect from the next scene that starts generating.
        """
        updated = await svc().poem_jobs.set_megapixels(poem_id, request.megapixels)
        if not updated:
            raise HTTPException(status_code=404, detail="poem job not found")
        return {"megapixels": request.megapixels}

    @app.post(
        "/v1/poem-jobs/{poem_id}/storyboard/reset",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def reset_storyboard(poem_id: str) -> dict:
        """Put the storyboard back into the generating state.

        Prompts Qwen has not written yet are generated in the background;
        existing prompts and videos are kept.
        """
        result = await svc().poem_jobs.reset_storyboard(poem_id)
        if result is None:
            raise HTTPException(status_code=404, detail="poem job not found")
        if not result["started"]:
            raise HTTPException(status_code=409, detail="job is already running")
        return result

    @app.post(
        "/v1/poem-jobs/{poem_id}/scenes/{scene_index}/regenerate-full",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def regenerate_poem_scene_full(poem_id: str, scene_index: int) -> dict:
        """Rewrite the scene's prompt with Qwen, then regenerate its video."""
        result = await svc().poem_jobs.regenerate_scene(
            poem_id, scene_index, new_prompt=True
        )
        if result is None:
            raise HTTPException(status_code=404, detail="poem job or scene not found")
        return result

    @app.post(
        "/v1/poem-jobs/{poem_id}/storyboard/retry",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def retry_storyboard(poem_id: str) -> dict:
        """Retry storyboard generation after it failed."""
        job = await asyncio.to_thread(svc().store.get_poem, poem_id)
        if not job:
            raise HTTPException(status_code=404, detail="poem job not found")
        if job.get("storyboard_status") != "failed":
            raise HTTPException(status_code=400, detail="storyboard is not in failed state")
        # Reset storyboard status and trigger retry
        await asyncio.to_thread(
            svc().store.update_poem,
            poem_id,
            storyboard_status="pending",
            storyboard_error=None,
        )
        task = asyncio.create_task(svc().poem_jobs.retry_storyboard(poem_id))
        svc().poem_jobs._tasks[f"{poem_id}_sb"] = task
        task.add_done_callback(lambda _t: svc().poem_jobs._tasks.pop(f"{poem_id}_sb", None))
        return {"status": "retrying"}

    @app.post(
        "/v1/poem-jobs/{poem_id}/resume",
        status_code=202,
        dependencies=[Depends(require_key)],
    )
    async def resume_poem_job(poem_id: str) -> dict:
        """Resume a failed or cancelled job from where it left off."""
        job = await asyncio.to_thread(svc().store.get_poem, poem_id)
        if not job:
            raise HTTPException(status_code=404, detail="poem job not found")
        if job["status"] not in ("failed", "cancelled", "timeout"):
            raise HTTPException(status_code=400, detail="job is not in a resumable state")
        # Reset job status and trigger continuation
        await asyncio.to_thread(
            svc().store.update_poem,
            poem_id,
            status="running",
            progress=0.0,
        )
        task = asyncio.create_task(svc().poem_jobs._run(poem_id))
        svc().poem_jobs._tasks[poem_id] = task
        task.add_done_callback(lambda _t: svc().poem_jobs._tasks.pop(poem_id, None))
        return {"status": "resumed"}

    return app


app = create_app()