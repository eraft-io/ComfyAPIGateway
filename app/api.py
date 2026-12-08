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
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .comfyui import ComfyUIClient, ComfyUIError
from .config import Settings
from .jobs import JobManager
from .provider import WorkflowProvider
from .store import JobStore
from .workflow import BindingError, WorkflowError

logger = logging.getLogger(__name__)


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


class Services:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = ComfyUIClient(settings.comfyui_url, settings.client_id)
        self.provider = WorkflowProvider(settings, self.client)
        self.store = JobStore(settings.db_path)
        self.jobs = JobManager(settings, self.client, self.provider, self.store)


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
        await services.jobs.start()
        try:
            await services.provider.get("t2v")
        except Exception as exc:  # noqa: BLE001 - start even if ComfyUI is down
            logger.warning("initial workflow compile failed: %s", exc)
        yield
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

    return app


app = create_app()