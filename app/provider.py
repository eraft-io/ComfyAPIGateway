"""Load ComfyUI workflows, compile them to API prompts and cache the results.

Supports multiple named workflows (``t2v`` / ``i2v``). Each compiled workflow is
kept warm and refreshed on a timer so operators can edit workflows in the ComfyUI
web UI without restarting the gateway. ``object_info`` is fetched once per refresh
to prune dangling nodes and expose combo options (e.g. aspect ratios).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from .comfyui import ComfyUIClient, ComfyUIError
from .config import Settings
from .workflow import CompiledWorkflow, WorkflowError, aspect_ratio_options

logger = logging.getLogger(__name__)


class WorkflowProvider:
    def __init__(self, settings: Settings, client: ComfyUIClient) -> None:
        self.settings = settings
        self.client = client
        self._lock = asyncio.Lock()
        self._compiled: dict[str, CompiledWorkflow] = {}
        self._aspect_ratios: dict[str, list[str]] = {}
        self._loaded_at: dict[str, float] = {}
        self._last_error: str | None = None

    # -- loading ------------------------------------------------------------
    async def _load_workflow_json(self, filename: str) -> tuple[dict, str]:
        if self.settings.workflow_source == "file":
            path = self.settings.local_workflow_path(filename)
            text = await asyncio.to_thread(path.read_text, "utf-8")
            return json.loads(text), f"file:{path.name}"
        remote = f"workflows/{filename}"
        try:
            raw = await self.client.userdata(remote)
            return json.loads(raw), f"userdata:{remote}"
        except (ComfyUIError, ValueError) as exc:
            logger.warning("userdata load failed (%s); falling back to local file", exc)
            path = self.settings.local_workflow_path(filename)
            text = await asyncio.to_thread(path.read_text, "utf-8")
            return json.loads(text), f"file:{path.name}"

    async def _compile(self, name: str, filename: str) -> CompiledWorkflow:
        workflow, source = await self._load_workflow_json(filename)
        object_info = await self.client.object_info()
        compiled = CompiledWorkflow(workflow, object_info, source)
        if compiled.unsupported_classes:
            logger.warning("workflow %s uses unknown classes: %s", name, compiled.unsupported_classes)
        self._aspect_ratios[name] = aspect_ratio_options(object_info)
        return compiled

    # -- public -------------------------------------------------------------
    def resolve(self, name: str) -> str:
        registry = self.settings.workflow_registry
        if name not in registry:
            raise WorkflowError(f"unknown workflow '{name}'; available: {sorted(registry)}")
        return registry[name]

    async def get(self, name: str = "t2v", force: bool = False) -> CompiledWorkflow:
        filename = self.resolve(name)
        async with self._lock:
            now = time.monotonic()
            cached = self._compiled.get(name)
            fresh = cached is not None and (
                now - self._loaded_at.get(name, 0.0) < self.settings.workflow_refresh_seconds
            )
            if cached is not None and fresh and not force:
                return cached
            try:
                compiled = await self._compile(name, filename)
            except (ComfyUIError, WorkflowError, ValueError, OSError) as exc:
                self._last_error = str(exc)
                if cached is not None:
                    logger.error("workflow %s refresh failed, keeping cached copy: %s", name, exc)
                    return cached
                raise
            self._compiled[name] = compiled
            self._loaded_at[name] = now
            self._last_error = None
            logger.info(
                "compiled workflow %s [%s] (%s): %d nodes, %d inputs",
                compiled.workflow_id,
                name,
                compiled.source,
                len(compiled.prompt),
                len(compiled.bindings),
            )
            return compiled

    async def describe(self, name: str = "t2v") -> dict[str, Any]:
        compiled = await self.get(name)
        info = compiled.describe(self._aspect_ratios.get(name, []))
        info["name"] = name
        return info

    async def build(
        self, name: str, params: dict[str, Any]
    ) -> tuple[dict[str, dict], dict[str, Any]]:
        compiled = await self.get(name)
        return compiled.build(params)

    @property
    def names(self) -> list[str]:
        return sorted(self.settings.workflow_registry)

    @property
    def last_error(self) -> str | None:
        return self._last_error