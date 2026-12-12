"""Integration tests for ffmpeg helpers (skipped when ffmpeg is absent)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from app.media import MediaError, MediaTools, _font_covers_text, _pick_subtitle_font, _tempo_filters, wrap_subtitle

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


def test_fit_audio_pads_short_recitation(tmp_path):
    media = MediaTools()
    src = tmp_path / "s0.mp3"
    _audio(src, dur=1.0)
    out = tmp_path / "s0.wav"

    async def run():
        tempo = await media.fit_audio(src, 2.0, out)
        assert tempo == 1.0
        assert abs(await media.probe_duration(out) - 2.0) < 0.1

    asyncio.run(run())


def test_fit_audio_speeds_up_long_recitation(tmp_path):
    media = MediaTools()
    src = tmp_path / "s0.mp3"
    _audio(src, dur=3.0)
    out = tmp_path / "s0.wav"

    async def run():
        tempo = await media.fit_audio(src, 1.5, out)
        # sped up instead of cut off, and exactly as long as the video
        # (an mp3 is a few hundredths longer than its nominal duration)
        assert tempo == pytest.approx(2.0, abs=0.05)
        assert abs(await media.probe_duration(out) - 1.5) < 0.1

    asyncio.run(run())


def test_fit_audio_chains_tempo_beyond_two(tmp_path):
    # one atempo instance only accepts a factor of up to 2
    assert _tempo_filters(2.0) == ["atempo=2.000000"]
    assert _tempo_filters(4.0) == ["atempo=2.0", "atempo=2.000000"]
    assert _tempo_filters(6.0) == ["atempo=2.0", "atempo=2.0", "atempo=1.500000"]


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


def test_wrap_subtitle_short_text():
    assert wrap_subtitle("床前明月光，疑是地上霜。") == ["床前明月光，疑是地上霜。"]
    assert wrap_subtitle("") == []
    assert wrap_subtitle("   \u200b\u200d  ") == []


def test_wrap_subtitle_long_text_wraps():
    text = "豫章故郡，洪都新府。星分翼轸，地接衡庐。襟三江而带五湖，控蛮荆而引瓯越。"
    lines = wrap_subtitle(text)
    assert all(len(line) <= 18 for line in lines)
    assert "".join(lines).replace("，", "").replace("。", "") == text.replace("，", "").replace("。", "")
    # a clause mark is not kept at the end of a line
    for line in lines[:-1]:
        assert not line.endswith("，") and not line.endswith("、")


def test_wrap_subtitle_strips_whitespace():
    # zero-width / fullwidth spaces are removed before wrapping
    assert wrap_subtitle("床前\u200b明月光，\u3000疑是地上霜。") == ["床前明月光，疑是地上霜。"]


def test_burn_subtitle_adds_text_to_clip(tmp_path):
    media = MediaTools()
    clip = tmp_path / "v.mp4"
    _clip(clip, dur=1.0)
    out = tmp_path / "v.subtitled.mp4"

    async def run():
        result = await media.burn_subtitle(
            clip, "床前明月光，疑是地上霜。", out, _songti_font()
        )
        assert Path(result).is_file()
        # the subtitled copy is as long as the source
        assert abs(await media.probe_duration(out) - 1.0) < 0.1
        # per-line text files are written next to the output
        assert (tmp_path / "v.subtitled.0.txt").is_file()

    asyncio.run(run())


def test_burn_subtitle_without_font(tmp_path):
    media = MediaTools()
    clip = tmp_path / "v.mp4"
    _clip(clip, dur=1.0)
    out = tmp_path / "v.subtitled.mp4"

    async def run():
        # without a font the call still succeeds (uses ffmpeg's default)
        result = await media.burn_subtitle(clip, "床前明月光。", out, None)
        assert Path(result).is_file()

    asyncio.run(run())


def test_burn_subtitle_empty_text(tmp_path):
    media = MediaTools()
    clip = tmp_path / "v.mp4"
    _clip(clip, dur=1.0)
    out = tmp_path / "v.subtitled.mp4"

    async def run():
        with pytest.raises(MediaError):
            await media.burn_subtitle(clip, "", out, _songti_font())

    asyncio.run(run())


def test_font_covers_text():
    songti = "/System/Library/Fonts/Supplemental/Songti.ttc"
    pingfang = "/System/Library/Fonts/PingFang.ttc"
    if not Path(songti).is_file() or not Path(pingfang).is_file():
        pytest.skip("macOS fonts not available")
    # common characters are in both fonts
    assert _font_covers_text(songti, "床前明月光")
    # rare characters are missing from Songti but present in PingFang
    assert not _font_covers_text(songti, "襜棨")
    assert _font_covers_text(pingfang, "襜棨")


def test_pick_subtitle_font_falls_back_for_rare_chars():
    songti = "/System/Library/Fonts/Supplemental/Songti.ttc"
    pingfang = "/System/Library/Fonts/PingFang.ttc"
    if not Path(songti).is_file() or not Path(pingfang).is_file():
        pytest.skip("macOS fonts not available")
    candidates = [songti, pingfang]
    # common text: stays on the elegant font
    assert _pick_subtitle_font("床前明月光", candidates) == songti
    # rare characters: falls back to the full-coverage font
    assert _pick_subtitle_font("襜棨", candidates) == pingfang


def test_burn_subtitle_falls_back_for_rare_chars(tmp_path):
    media = MediaTools()
    clip = tmp_path / "v.mp4"
    _clip(clip, dur=1.0)
    out = tmp_path / "v.subtitled.mp4"
    songti = "/System/Library/Fonts/Supplemental/Songti.ttc"
    pingfang = "/System/Library/Fonts/PingFang.ttc"
    if not Path(songti).is_file() or not Path(pingfang).is_file():
        pytest.skip("macOS fonts not available")

    async def run():
        # Songti lacks 襜: the call should fall back to PingFang and still render
        result = await media.burn_subtitle(clip, "襜帷", out, [songti, pingfang])
        assert Path(result).is_file()

    asyncio.run(run())


def _songti_font() -> str | None:
    """A Chinese font available on the test machine, or None to skip."""
    import os
    candidates = [
        "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/System/Library/Fonts/Supplemental/Kaiti.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    pytest.skip("no Chinese font available on this machine")