"""Verify the gateway-wide generation gate serializes ComfyUI submissions.

With ``max_concurrent_jobs=1`` a second job must not be queued upstream until the
first one reaches a terminal state, preventing heavy prompts from piling up and
OOMing the GPU.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.config import Settings
from app.jobs import JobManager
from app.provider import WorkflowProvider
from app.store import JobStore

OBJECT_INFO = json.loads(
    (Path(__file__).parent / "fixtures" / "object_info.json").read_text("utf-8")
)


class GateClient:
    """Fake ComfyUI client whose jobs stay 'running' until explicitly released."""

    def __init__(self, base_url: str, client_id: str, timeout: float = 30.0) -> None:
        self.queued: list[str] = []
        self.allow: dict[str, bool] = {}
        self._n = 0

    async def aclose(self) -> None:
        pass

    async def object_info(self) -> dict:
        return OBJECT_INFO

    async def system_stats(self) -> dict:
        return {"system": {}}

    async def queue_prompt(self, prompt, extra_data=None, workflow_metadata=None) -> dict:
        self._n += 1
        pid = f"pid-{self._n}"
        self.queued.append(pid)
        return {"prompt_id": pid, "number": self._n, "node_errors": {}}

    async def history(self, prompt_id: str) -> dict:
        if self.allow.get(prompt_id):
            return {prompt_id: {"status": {"status_str": "success"}, "outputs": {}}}
        return {}

    async def queue(self) -> dict:
        running = [[0, pid] for pid in self.queued if not self.allow.get(pid)]
        return {"queue_running": running, "queue_pending": []}

    async def view(self, filename, subfolder, kind) -> bytes:
        return b"x"

    async def upload_image(self, data, filename, overwrite=True, subfolder="") -> dict:
        return {"name": filename, "subfolder": subfolder, "type": "input"}

    @staticmethod
    def image_value(upload) -> str:
        return upload["name"]

    async def interrupt(self) -> None:
        pass

    async def userdata(self, path: str) -> bytes:
        return b"{}"

    def ws_url(self) -> str:
        return "ws://fake/ws"

    async def listen(self):
        await asyncio.sleep(3600)
        yield {}


def test_submissions_are_serialized(tmp_path):
    settings = Settings(
        workflow_source="file",
        data_dir=tmp_path,
        poll_interval_seconds=0.02,
        job_timeout_seconds=30,
        queue_miss_limit=1000,
        max_concurrent_jobs=1,
    )
    store = JobStore(settings.db_path)
    client = GateClient(settings.comfyui_url, settings.client_id)
    provider = WorkflowProvider(settings, client)
    mgr = JobManager(settings, client, provider, store)

    async def run():
        await mgr.start()
        j1 = await mgr.submit({"prompt": "a"})
        j2 = await mgr.submit({"prompt": "b"})
        assert j1["status"] == "queued" and j1["prompt_id"] is None
        await asyncio.sleep(0.2)
        # only the first job has been queued upstream; the second waits on the gate
        assert client.queued == ["pid-1"]
        # release the first -> second may now be queued
        client.allow["pid-1"] = True
        await asyncio.sleep(0.3)
        assert client.queued == ["pid-1", "pid-2"]
        client.allow["pid-2"] = True
        await asyncio.sleep(0.3)
        assert store.get(j1["id"])["status"] == "completed"
        assert store.get(j2["id"])["status"] == "completed"
        assert store.get(j1["id"])["prompt_id"] == "pid-1"
        assert store.get(j2["id"])["prompt_id"] == "pid-2"
        await mgr.aclose()

    asyncio.run(run())
    store.close()
