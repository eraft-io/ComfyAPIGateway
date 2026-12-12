"""ffmpeg/ffprobe helpers: probe durations, normalize+concat scene videos,
pad/concat recitation audio, and mix recitation over ambient sound.

All subprocess calls run in a thread so the event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class MediaError(RuntimeError):
    pass


# Subtitle lines break after these marks (kept with the text before them).
_SENTENCE_END = "。！？；"
_CLAUSE_END = "，、,"


def _filter_escape(value: str) -> str:
    """Quote a path for use inside an ffmpeg filter."""
    return str(value).replace("\\", "\\\\").replace("'", "'\\''")


def _font_covers_text(font_file: str, text: str) -> bool:
    """Whether a font file has glyphs for every non-space character in text.

    ffmpeg uses face 0 of a TTC, so only that face is checked.
    """
    if not font_file or not Path(font_file).is_file():
        return False
    try:
        from fontTools.ttLib import TTCollection, TTFont
        if font_file.lower().endswith((".ttc", ".otc")):
            cmap = TTCollection(font_file).fonts[0].getBestCmap()
        else:
            cmap = TTFont(font_file).getBestCmap()
    except Exception:  # noqa: BLE001 - unreadable font is treated as covering
        return True
    return all(ord(c) in cmap for c in text if not c.isspace())


def _pick_subtitle_font(text: str, fonts: str | list[str] | None) -> str | None:
    """Pick the first font that covers every character, falling back gracefully.

    Elegant serif fonts (Kai, Song) are tried first; when they lack a rare
    character a full-coverage sans-serif takes over so no glyph is missing.
    """
    if not fonts:
        return None
    if isinstance(fonts, str):
        fonts = [fonts]
    for font in fonts:
        if _font_covers_text(font, text):
            return font
    # nothing covers everything: use the first candidate (best effort)
    return fonts[0] if fonts else None


def wrap_subtitle(text: str, max_chars: int = 18) -> list[str]:
    """Split a poem line into subtitle lines of at most max_chars characters.

    Lines break after sentence marks first, then after clause marks, so the
    text stays large enough to read instead of being squeezed into one line.
    """
    text = re.sub(r"[\s\u200b-\u200d\ufeff]+", "", text or "")
    if not text:
        return []
    segments = re.findall(rf"[^{_SENTENCE_END}]+[{_SENTENCE_END}]?", text)
    lines: list[str] = []
    for segment in segments:
        if lines and len(lines[-1]) + len(segment) <= max_chars:
            lines[-1] += segment
        else:
            lines.append(segment)
    wrapped: list[str] = []
    for line in lines:
        while len(line) > max_chars:
            # keep the clause mark with the line it ends
            cut = max(line.rfind(mark, 1, max_chars + 1) for mark in _CLAUSE_END) + 1
            line, rest = line[:cut or max_chars], line[cut or max_chars:]
            wrapped.append(line)
            line = rest
        wrapped.append(line)
    # a clause mark at the end of a line only adds noise
    return [
        line.rstrip(_CLAUSE_END) if i < len(wrapped) - 1 else line
        for i, line in enumerate(wrapped)
    ]


def _tempo_filters(tempo: float) -> list[str]:
    """atempo filters that speed up by ``tempo`` (> 1).

    One atempo instance only accepts a factor of up to 2 on older ffmpeg
    versions, so larger factors are chained.
    """
    filters: list[str] = []
    while tempo > 2.0:
        filters.append("atempo=2.0")
        tempo /= 2.0
    filters.append(f"atempo={tempo:.6f}")
    return filters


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

    async def fit_audio(
        self, path: str | Path, target_dur: float, out: str | Path
    ) -> float:
        """Make a recitation last exactly target_dur seconds, like its scene video.

        A shorter recitation is padded with silence at the end. A longer one is
        sped up (pitch preserved) instead of being cut off. Returns the tempo
        that was applied (1.0 when the recitation was only padded).
        """
        src_dur = await self.probe_duration(path)
        out = str(out)
        tail = f"atrim=duration={target_dur:.3f},aresample=48000"
        tempo = max(src_dur / target_dur, 1.0)
        if tempo > 1.05:
            filters = ",".join(_tempo_filters(tempo)) + "," + tail
        else:
            tempo = 1.0
            filters = "apad," + tail
        await self._run(
            [
                self.ffmpeg, "-y", "-i", str(path),
                "-filter_complex", f"[0:a]{filters}[out]",
                "-map", "[out]", "-c:a", "pcm_s16le", out,
            ]
        )
        return tempo

    async def burn_subtitle(
        self, video: str | Path, text: str, out: str | Path, fonts: str | list[str] | None = None
    ) -> str:
        """Burn a poem line into a copy of a scene video, centered near the bottom.

        The text fades in over the first moments and is shown for the whole
        clip. The source video is left untouched. *fonts* is an ordered list
        of font candidates: the first that covers every character in the text
        is used, so rare characters still render even when the elegant font
        lacks them.
        """
        lines = wrap_subtitle(text)
        if not lines:
            raise MediaError("cannot burn a subtitle without text")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)

        font_file = _pick_subtitle_font("".join(lines), fonts)
        if fonts and font_file != (fonts[0] if isinstance(fonts, list) else fonts):
            logger.info("subtitle font fell back to %s for rare characters", font_file)
        font = f"fontfile='{_filter_escape(font_file)}':" if font_file else ""
        # large enough to read, small enough that the longest line fits
        size = f"min(h/12\\,w/{max(len(line) for line in lines)}*0.9)"
        draws = []
        for number, line in enumerate(lines):
            # one text file per line: this ffmpeg cannot pick a line itself
            text_file = out.with_name(f"{out.stem}.{number}.txt")
            text_file.write_text(line, encoding="utf-8")
            # the block of lines sits on a common baseline area at the bottom
            above = len(lines) - 1 - number
            draws.append(
                f"drawtext={font}textfile='{_filter_escape(str(text_file))}'"
                f":fontsize='{size}':fontcolor=white"
                ":borderw=1.2:bordercolor=black@0.45:shadowx=0:shadowy=3:shadowcolor=black@0.6"
                f":x=(w-text_w)/2:y=h*0.9-{above}*({size})*1.45-text_h"
                ":alpha='if(lt(t\\,0.6)\\,t/0.6\\,1)'"
            )
        await self._run(
            [
                self.ffmpeg, "-y", "-v", "error", "-i", str(video),
                "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2," + ",".join(draws),
                "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                "-pix_fmt", "yuv420p", "-c:a", "copy", str(out),
            ]
        )
        return str(out)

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