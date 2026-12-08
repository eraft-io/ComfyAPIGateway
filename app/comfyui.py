"""Async HTTP + websocket client for a ComfyUI server (``/api`` routes)."""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

import httpx

logger = logging.getLogger(__name__)


class ComfyUIError(Exception):
    """Raised when the ComfyUI server rejects a request or is unreachable."""


class ComfyUIClient:
    def __init__(self, base_url: str, client_id: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.client_id = client_id
        self._http = httpx.AsyncClient(base_url=self.base_url, timeout=timeout)

    async def aclose(self) -> None:
        await self._http.aclose()

    # -- low level ----------------------------------------------------------
    async def _get(self, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = await self._http.get(path, **kwargs)
        except httpx.HTTPError as exc:
            raise ComfyUIError(f"GET {path} failed: {exc}") from exc
        if resp.status_code >= 400:
            raise ComfyUIError(f"GET {path} -> {resp.status_code}: {resp.text[:500]}")
        return resp

    async def _post(self, path: str, payload: dict) -> dict:
        try:
            resp = await self._http.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise ComfyUIError(f"POST {path} failed: {exc}") from exc
        if resp.status_code >= 400:
            raise ComfyUIError(f"POST {path} -> {resp.status_code}: {resp.text[:1000]}")
        try:
            return resp.json()
        except ValueError as exc:
            raise ComfyUIError(f"POST {path} returned non-JSON body") from exc

    # -- public API ---------------------------------------------------------
    async def object_info(self) -> dict:
        return (await self._get("/api/object_info")).json()

    async def queue_prompt(
        self,
        prompt: dict[str, dict],
        extra_data: dict | None = None,
        workflow_metadata: dict | None = None,
    ) -> dict:
        payload: dict[str, Any] = {"client_id": self.client_id, "prompt": prompt}
        if extra_data is not None:
            payload["extra_data"] = extra_data
        if workflow_metadata is not None:
            payload["workflow_metadata"] = workflow_metadata
        return await self._post("/api/prompt", payload)

    async def history(self, prompt_id: str) -> dict:
        return (await self._get(f"/api/history/{prompt_id}")).json()

    async def queue(self) -> dict:
        return (await self._get("/api/queue")).json()

    async def interrupt(self) -> None:
        await self._post("/api/interrupt", {})

    async def view(self, filename: str, subfolder: str, kind: str) -> bytes:
        resp = await self._get(
            "/api/view",
            params={"filename": filename, "subfolder": subfolder, "type": kind},
        )
        return resp.content

    async def upload_image(
        self, data: bytes, filename: str, overwrite: bool = True, subfolder: str = ""
    ) -> dict:
        """Upload an image to ComfyUI's input dir; return {name, subfolder, type}."""
        import mimetypes

        content_type = mimetypes.guess_type(filename)[0] or "image/png"
        form = {"overwrite": "true" if overwrite else "false"}
        if subfolder:
            form["subfolder"] = subfolder
        try:
            resp = await self._http.post(
                "/api/upload/image",
                files={"image": (filename, data, content_type)},
                data=form,
            )
        except httpx.HTTPError as exc:
            raise ComfyUIError(f"image upload failed: {exc}") from exc
        if resp.status_code >= 400:
            raise ComfyUIError(f"image upload -> {resp.status_code}: {resp.text[:500]}")
        try:
            return resp.json()
        except ValueError as exc:
            raise ComfyUIError("image upload returned non-JSON body") from exc

    @staticmethod
    def image_value(upload: dict) -> str:
        """Turn an upload result into the LoadImage ``image`` widget value."""
        name = upload["name"]
        subfolder = upload.get("subfolder") or ""
        return f"{subfolder}/{name}" if subfolder else name

    async def userdata(self, path: str) -> bytes:
        from urllib.parse import quote

        resp = await self._get(f"/api/userdata/{quote(path, safe='')}")
        return resp.content

    async def system_stats(self) -> dict:
        return (await self._get("/api/system_stats")).json()

    # -- websocket ----------------------------------------------------------
    def ws_url(self) -> str:
        scheme = "wss" if self.base_url.startswith("https") else "ws"
        host = self.base_url.split("://", 1)[-1]
        return f"{scheme}://{host}/ws?clientId={self.client_id}"

    async def listen(self) -> AsyncIterator[dict]:
        """Yield decoded JSON websocket messages (progress / status / execution)."""
        import websockets

        # ComfyUI's event loop blocks during heavy sampling, so it cannot answer
        # client keepalive pings in time. Disable client-side pings to avoid
        # spurious 1011 keepalive timeouts; the server still pings us and the
        # library answers pongs automatically.
        async with websockets.connect(
            self.ws_url(), max_size=None, ping_interval=None
        ) as ws:
            async for raw in ws:
                if isinstance(raw, (bytes, bytearray)):
                    continue  # binary preview frames are ignored
                try:
                    message = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(message, dict):
                    yield message