"""Integration tests for ffmpeg helpers (skipped when ffmpeg is absent)."""

from __future__ import annotations

import asyncio
import shutil
import subprocess

import pytest

from app.media import MediaTools

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")


def _clip(path, dur=1.0, w=64, h=64, color="red", freq=440):
    subprocess.run(
        [
            FFMPEG, "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:d={dur}:r=24",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={dur}",
            "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True, capture_output=True,
    )


def _audio(path, dur=1.0, freq=440):
    codec = "libmp3lame" if str(path).endswith(".mp3") else "pcm_s16le"
    subprocess.run(
        [
            FFMPEG, "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={dur}",
            "-c:a", codec, str(path),
        ],
        check=True, capture_output=True,
    )


def test_probe_duration_and_spec(tmp_path):
    media = MediaTools()
    clip = tmp_path / "a.mp4"
    _clip(clip, dur=1.0)

    async def run():
        dur = await media.probe_duration(clip)
        assert abs(dur - 1.0) < 0.2
        assert await media.has_audio(clip)
        w, h, fps = await media.probe_video_spec(clip)
        assert (w, h) == (64, 64)
        assert fps == 24

    asyncio.run(run())


def test_concat_videos(tmp_path):
    media = MediaTools()
    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _clip(a, dur=1.0, color="red")
    _clip(b, dur=1.5, color="blue")
    out = tmp_path / "concat.mp4"

    async def run():
        await media.concat_videos([a, b], out, 64, 64, 24)
        dur = await media.probe_duration(out)
        assert abs(dur - 2.5) < 0.4
        assert await media.has_audio(out)

    asyncio.run(run())


def test_pad_audio(tmp_path):
    media = MediaTools()
    src = tmp_path / "v.mp3"
    _audio(src, dur=1.0)
    out = tmp_path / "pad.wav"

    async def run():
        await media.pad_audio(src, 2.0, out)
        dur = await media.probe_duration(out)
        assert abs(dur - 2.0) < 0.1

    asyncio.run(run())


def test_concat_audio(tmp_path):
    media = MediaTools()
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _audio(a, dur=1.0)
    _audio(b, dur=1.5)
    out = tmp_path / "voice.wav"

    async def run():
        await media.concat_audio([a, b], out)
        dur = await media.probe_duration(out)
        assert abs(dur - 2.5) < 0.15

    asyncio.run(run())


def test_mix_with_ambient(tmp_path):
    media = MediaTools()
    video = tmp_path / "v.mp4"
    _clip(video, dur=2.0)
    voice = tmp_path / "voice.wav"
    _audio(voice, dur=2.0)
    out = tmp_path / "final.mp4"

    async def run():
        await media.mix(video, voice, out, ambient_vol=0.12)
        assert await media.has_audio(out)
        dur = await media.probe_duration(out)
        assert abs(dur - 2.0) < 0.3

    asyncio.run(run())


def test_mix_voice_only(tmp_path):
    media = MediaTools()
    video = tmp_path / "v.mp4"
    _clip(video, dur=2.0)
    voice = tmp_path / "voice.wav"
    _audio(voice, dur=2.0)
    out = tmp_path / "final.mp4"

    async def run():
        await media.mix(video, voice, out, ambient_vol=0)
        assert await media.has_audio(out)

    asyncio.run(run())