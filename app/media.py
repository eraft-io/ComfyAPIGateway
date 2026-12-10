"""ffmpeg/ffprobe helpers: probe durations, normalize+concat scene videos,
pad/concat recitation audio, and mix recitation over ambient sound.

All subprocess calls run in a thread so the event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class MediaError(RuntimeError):
    pass


class MediaTools:
    def __init__(self, ffmpeg_bin: str = "", ffprobe_bin: str = "") -> None:
        self.ffmpeg = ffmpeg_bin or shutil.which("ffmpeg") or "ffmpeg"
        self.ffprobe = ffprobe_bin or shutil.which("ffprobe") or "ffprobe"

    async def _run(self, cmd: list[str]) -> str:
        def run() -> str:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise MediaError(
                    f"{cmd[0]} failed ({proc.returncode}): {proc.stderr[-800:]}"
                )
            return proc.stdout

        return await asyncio.to_thread(run)

    async def probe_duration(self, path: str | Path) -> float:
        out = await self._run(
            [
                self.ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ]
        )
        try:
            return float(out.strip())
        except ValueError as exc:
            raise MediaError(f"cannot probe duration of {path}: {out!r}") from exc

    async def has_audio(self, path: str | Path) -> bool:
        out = await self._run(
            [
                self.ffprobe, "-v", "error", "-select_streams", "a",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0", str(path),
            ]
        )
        return "audio" in out

    async def probe_video_spec(self, path: str | Path) -> tuple[int, int, int]:
        """Return (width, height, fps) of the first video stream."""
        out = await self._run(
            [
                self.ffprobe, "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height,avg_frame_rate",
                "-of", "json", str(path),
            ]
        )
        stream = json.loads(out)["streams"][0]
        w, h = int(stream["width"]), int(stream["height"])
        num, _, den = str(stream.get("avg_frame_rate", "24/1")).partition("/")
        fps = float(num) / float(den or 1)
        return w, h, max(1, int(round(fps)))

    async def concat_videos(
        self, paths: list[str | Path], out: str | Path, w: int, h: int, fps: int
    ) -> str:
        """Scale/pad every clip to w x h @ fps, then concat (video + audio)."""
        n = len(paths)
        if n == 0:
            raise MediaError("no videos to concat")
        durations = [await self.probe_duration(p) for p in paths]
        audio_flags = [await self.has_audio(p) for p in paths]
        inputs: list[str] = []
        for p in paths:
            inputs += ["-i", str(p)]
        filters: list[str] = []
        vlabels: list[str] = []
        alabels: list[str] = []
        for i, (dur, has_a) in enumerate(zip(durations, audio_flags)):
            filters.append(
                f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps}[v{i}]"
            )
            vlabels.append(f"[v{i}]")
            if has_a:
                filters.append(f"[{i}:a]aresample=48000[a{i}]")
            else:
                filters.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=48000,"
                    f"atrim=duration={dur:.3f}[a{i}]"
                )
            alabels.append(f"[a{i}]")
        filters.append("".join(vlabels) + f"concat=n={n}:v=1:a=0[outv]")
        filters.append("".join(alabels) + f"concat=n={n}:v=0:a=1[outa]")
        out = str(out)
        await self._run(
            [
                self.ffmpeg, "-y", *inputs,
                "-filter_complex", ";".join(filters),
                "-map", "[outv]", "-map", "[outa]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-c:a", "aac", "-b:a", "192k",
                out,
            ]
        )
        return out

    async def pad_audio(self, path: str | Path, target_dur: float, out: str | Path) -> str:
        """Pad audio with silence so it lasts exactly target_dur seconds."""
        out = str(out)
        await self._run(
            [
                self.ffmpeg, "-y", "-i", str(path),
                "-filter_complex",
                f"[0:a]apad,atrim=duration={target_dur:.3f},aresample=48000[out]",
                "-map", "[out]", "-c:a", "pcm_s16le", out,
            ]
        )
        return out

    async def concat_audio(self, paths: list[str | Path], out: str | Path) -> str:
        n = len(paths)
        if n == 0:
            raise MediaError("no audio to concat")
        inputs: list[str] = []
        for p in paths:
            inputs += ["-i", str(p)]
        filters = [f"[{i}:a]aresample=48000[a{i}]" for i in range(n)]
        labels = "".join(f"[a{i}]" for i in range(n))
        filters.append(f"{labels}concat=n={n}:v=0:a=1[outa]")
        out = str(out)
        await self._run(
            [
                self.ffmpeg, "-y", *inputs,
                "-filter_complex", ";".join(filters),
                "-map", "[outa]", "-c:a", "pcm_s16le", out,
            ]
        )
        return out

    async def mix(
        self, video: str | Path, voice: str | Path, out: str | Path, ambient_vol: float = 0.0
    ) -> str:
        """Mux recitation over the video's ambient audio (ambient_vol=0 -> voice only)."""
        out = str(out)
        if ambient_vol <= 0:
            await self._run(
                [
                    self.ffmpeg, "-y", "-i", str(video), "-i", str(voice),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out,
                ]
            )
            return out
        await self._run(
            [
                self.ffmpeg, "-y", "-i", str(video), "-i", str(voice),
                "-filter_complex",
                f"[0:a]volume={ambient_vol}[bg];[1:a]volume=1.0[v];"
                f"[bg][v]amix=inputs=2:duration=first:normalize=0[a]",
                "-map", "0:v:0", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", out,
            ]
        )
        return out