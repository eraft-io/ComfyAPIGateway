"""Job lifecycle: submit to ComfyUI, track progress, fetch outputs, fire webhooks.

Tracking is polling-first (history is the source of truth) with a best-effort
websocket monitor for live progress. This keeps the gateway correct even if the
websocket drops, while still giving callers a smooth progress percentage.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import httpx

from .comfyui import ComfyUIClient, ComfyUIError
from .config import Settings
from .provider import WorkflowProvider
from .store import JobStore

logger = logging.getLogger(__name__)


class JobManager:
    def __init__(
        self,
        settings: Settings,
        client: ComfyUIClient,
        provider: WorkflowProvider,
        store: JobStore,
    ) -> None:
        self.settings = settings
        self.client = client
        self.provider = provider
        self.store = store
        self._tasks: dict[str, asyncio.Task] = {}
        self._ws_task: asyncio.Task | None = None
        self._stopping = False
        # Gateway-wide generation gate: hold from queue_prompt until the job reaches
        # a terminal state so only ``max_concurrent_jobs`` run at once (serial by
        # default). This prevents heavy prompts piling up and OOMing the GPU.
        self._gate = asyncio.Semaphore(max(1, settings.max_concurrent_jobs))

    # -- lifecycle ----------------------------------------------------------
    async def start(self) -> None:
        self._stopping = False
        self._ws_task = asyncio.create_task(self._ws_monitor())
        # resume tracking jobs that were active before a restart
        for job in await asyncio.to_thread(self.store.active):
            if job.get("prompt_id"):
                self._spawn(job["id"], job["prompt_id"])

    async def aclose(self) -> None:
        self._stopping = True
        if self._ws_task:
            self._ws_task.cancel()
        for task in list(self._tasks.values()):
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        if self._ws_task:
            await asyncio.gather(self._ws_task, return_exceptions=True)

    def _spawn(self, job_id: str, prompt_id: str) -> None:
        task = asyncio.create_task(self._track_gated(job_id, prompt_id))
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))

    async def _track_gated(self, job_id: str, prompt_id: str) -> None:
        async with self._gate:
            await self._track(job_id, prompt_id)

    def _spawn_execute(self, job_id: str, prompt: dict, extra_data: dict,
                       workflow_metadata: dict) -> None:
        task = asyncio.create_task(
            self._execute(job_id, prompt, extra_data, workflow_metadata)
        )
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))

    async def _execute(self, job_id: str, prompt: dict, extra_data: dict,
                       workflow_metadata: dict) -> None:
        """Queue the prompt and track it to completion while holding the gate."""
        async with self._gate:
            if self._stopping:
                return
            try:
                result = await self.client.queue_prompt(
                    prompt, extra_data=extra_data, workflow_metadata=workflow_metadata
                )
            except ComfyUIError as exc:
                await asyncio.to_thread(
                    self.store.update, job_id, status="failed",
                    error=f"ComfyUI rejected the prompt: {exc}",
                )
                await self._webhook(job_id)
                return
            node_errors = result.get("node_errors") or {}
            if node_errors:
                await asyncio.to_thread(
                    self.store.update, job_id, status="failed",
                    error=f"ComfyUI node errors: {node_errors}",
                )
                await self._webhook(job_id)
                return
            prompt_id = result.get("prompt_id")
            if not prompt_id:
                await asyncio.to_thread(
                    self.store.update, job_id, status="failed",
                    error=f"ComfyUI returned no prompt_id: {result}",
                )
                await self._webhook(job_id)
                return
            await asyncio.to_thread(self.store.update, job_id, prompt_id=prompt_id)
            await self._track(job_id, prompt_id)

    # -- submit -------------------------------------------------------------
    async def submit(
        self,
        params: dict[str, Any],
        webhook_url: str | None = None,
        workflow: str = "t2v",
        image_bytes: bytes | None = None,
        image_filename: str | None = None,
    ) -> dict:
        compiled = await self.provider.get(workflow)
        params = dict(params)
        if image_bytes is not None:
            upload = await self.client.upload_image(image_bytes, image_filename or "input.png")
            params["image"] = self.client.image_value(upload)
        prompt, applied = compiled.build(params)
        # Send the real UI workflow as pnginfo metadata. ComfyUI's jobs API reads
        # extra_pnginfo["workflow"]["id"]; passing None there crashes it.
        extra_data = {"extra_pnginfo": {"workflow": compiled.workflow}}
        workflow_metadata = {"workflow_id": compiled.workflow_id}
        # Persist immediately (prompt_id assigned once the gate frees up) so the
        # caller gets a 202 right away; execution is serialized in the background.
        job = await asyncio.to_thread(
            self.store.create, params, applied, None, "queued", webhook_url, workflow
        )
        self._spawn_execute(job["id"], prompt, extra_data, workflow_metadata)
        return job

    async def cancel(self, job_id: str) -> dict | None:
        job = await asyncio.to_thread(self.store.get, job_id)
        if not job:
            return None
        if job["status"] in {"completed", "failed", "timeout", "cancelled"}:
            return job
        try:
            await self.client.interrupt()
        except ComfyUIError as exc:
            logger.warning("interrupt failed for %s: %s", job_id, exc)
        return await asyncio.to_thread(self.store.update, job_id, status="cancelled")

    # -- tracking -----------------------------------------------------------
    async def _track(self, job_id: str, prompt_id: str) -> None:
        deadline = time.monotonic() + self.settings.job_timeout_seconds
        misses = 0
        try:
            while not self._stopping:
                if time.monotonic() > deadline:
                    await self._on_timeout(job_id)
                    return
                try:
                    history = await self.client.history(prompt_id)
                except ComfyUIError as exc:
                    logger.warning("history poll failed for %s: %s", prompt_id, exc)
                    await asyncio.sleep(self.settings.poll_interval_seconds)
                    continue
                record = history.get(prompt_id)
                if record:
                    status = (record.get("status") or {}).get("status_str")
                    if status == "success" or record.get("outputs"):
                        await self._on_success(job_id, prompt_id, record)
                        return
                    if status == "error":
                        await self._on_error(job_id, record)
                        return
                    await asyncio.to_thread(self.store.update, job_id, status="running")
                else:
                    in_queue = await self._in_queue(prompt_id)
                    if in_queue:
                        misses = 0
                        await asyncio.to_thread(
                            self.store.update, job_id, status=in_queue
                        )
                    else:
                        misses += 1
                        if misses >= self.settings.queue_miss_limit:
                            await asyncio.to_thread(
                                self.store.update,
                                job_id,
                                status="failed",
                                error="prompt disappeared from queue and history",
                            )
                            await self._webhook(job_id)
                            return
                await asyncio.sleep(self.settings.poll_interval_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - keep the loop alive
            logger.exception("tracking crashed for %s", job_id)
            await asyncio.to_thread(
                self.store.update, job_id, status="failed", error=str(exc)
            )
            await self._webhook(job_id)

    async def _in_queue(self, prompt_id: str) -> str | None:
        try:
            queue = await self.client.queue()
        except ComfyUIError:
            return None
        for item in queue.get("queue_running") or []:
            if isinstance(item, list) and len(item) > 1 and item[1] == prompt_id:
                return "running"
        for item in queue.get("queue_pending") or []:
            if isinstance(item, list) and len(item) > 1 and item[1] == prompt_id:
                return "queued"
        return None

    async def _on_success(self, job_id: str, prompt_id: str, record: dict) -> None:
        outputs = await self._download_outputs(job_id, record.get("outputs") or {})
        await asyncio.to_thread(
            self.store.update,
            job_id,
            status="completed",
            progress=1.0,
            outputs=outputs,
        )
        await self._webhook(job_id)

    async def _on_error(self, job_id: str, record: dict) -> None:
        status = record.get("status") or {}
        messages = status.get("messages") or []
        detail = ""
        for message in messages:
            if isinstance(message, list) and len(message) > 1 and isinstance(message[1], dict):
                body = message[1]
                detail = body.get("exception_message") or body.get("error") or str(body)
                break
        await asyncio.to_thread(
            self.store.update, job_id, status="failed", error=detail or "execution error"
        )
        await self._webhook(job_id)

    async def _on_timeout(self, job_id: str) -> None:
        if self.settings.allow_interrupt_on_timeout:
            try:
                await self.client.interrupt()
            except ComfyUIError:
                pass
        await asyncio.to_thread(
            self.store.update, job_id, status="timeout", error="job exceeded timeout"
        )
        await self._webhook(job_id)

    # -- outputs ------------------------------------------------------------
    async def _download_outputs(self, job_id: str, outputs: dict) -> list[dict]:
        job_dir = self.settings.outputs_dir / job_id
        await asyncio.to_thread(job_dir.mkdir, parents=True, exist_ok=True)
        collected: list[dict] = []
        for node_id, node_output in outputs.items():
            if not isinstance(node_output, dict):
                continue
            for key, items in node_output.items():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict) or "filename" not in item:
                        continue
                    entry = await self._download_one(job_dir, node_id, key, item)
                    if entry:
                        collected.append(entry)
        return collected

    async def _download_one(
        self, job_dir: Path, node_id: str, key: str, item: dict
    ) -> dict | None:
        filename = item["filename"]
        subfolder = item.get("subfolder", "")
        kind = item.get("type", "output")
        try:
            data = await self.client.view(filename, subfolder, kind)
        except ComfyUIError as exc:
            logger.warning("download failed %s/%s: %s", subfolder, filename, exc)
            return None
        safe_name = filename.replace("/", "_")
        local = job_dir / safe_name
        await asyncio.to_thread(local.write_bytes, data)
        return {
            "node_id": node_id,
            "kind": key,
            "filename": filename,
            "subfolder": subfolder,
            "type": kind,
            "size": len(data),
            "local_path": str(local),
            "metadata": item.get("metadata"),
        }

    # -- webhook ------------------------------------------------------------
    async def _webhook(self, job_id: str) -> None:
        job = await asyncio.to_thread(self.store.get, job_id)
        if not job or not job.get("webhook_url"):
            return
        payload = {
            "job_id": job["id"],
            "prompt_id": job["prompt_id"],
            "status": job["status"],
            "progress": job["progress"],
            "error": job["error"],
            "outputs": job["outputs"],
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.webhook_timeout_seconds) as http:
                resp = await http.post(job["webhook_url"], json=payload)
            state = f"delivered:{resp.status_code}"
        except httpx.HTTPError as exc:
            state = f"failed:{exc}"
            logger.warning("webhook for %s failed: %s", job_id, exc)
        await asyncio.to_thread(self.store.update, job_id, webhook_state=state)

    # -- websocket progress -------------------------------------------------
    async def _ws_monitor(self) -> None:
        backoff = 1.0
        while not self._stopping:
            try:
                async for message in self.client.listen():
                    backoff = 1.0
                    await self._handle_ws(message)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if self._stopping:
                    return
                logger.warning("websocket monitor reconnecting after error: %s", exc)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 30.0)

    async def _handle_ws(self, message: dict) -> None:
        kind = message.get("type")
        data = message.get("data") or {}
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            return
        if kind == "progress":
            value = data.get("value") or 0
            maximum = data.get("max") or 1
            try:
                ratio = max(0.0, min(1.0, value / maximum))
            except (TypeError, ZeroDivisionError):
                return
            job = await asyncio.to_thread(self.store.by_prompt, prompt_id)
            if job and job["status"] in {"queued", "running"}:
                await asyncio.to_thread(
                    self.store.update, job["id"], status="running", progress=ratio
                )
        elif kind == "execution_success":
            job = await asyncio.to_thread(self.store.by_prompt, prompt_id)
            if job and job["status"] in {"queued", "running"}:
                await asyncio.to_thread(self.store.update, job["id"], progress=1.0)