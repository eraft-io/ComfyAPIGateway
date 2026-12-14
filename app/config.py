"""Runtime configuration loaded from environment variables (optionally .env)."""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Preferred fonts for scene subtitles (Kai > Song > sans-serif fallback).
# Rare characters not in the elegant fonts are picked up by the later,
# full-coverage entries so no glyph is ever missing.
_SUBTITLE_FONTS = (
    "/System/Library/Fonts/Supplemental/Kaiti.ttc",  # macOS 楷体
    "/System/Library/Fonts/Supplemental/Songti.ttc",  # macOS 宋体
    "/System/Library/Fonts/PingFang.ttc",  # macOS 苹方（全量回退）
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",  # macOS 最后兜底
    "/Library/Fonts/Arial Unicode.ttf",
    "C:/Windows/Fonts/simkai.ttf",  # Windows 楷体
    "C:/Windows/Fonts/simsun.ttc",  # Windows 宋体
    "C:/Windows/Fonts/msyh.ttc",  # Windows 雅黑（全量回退）
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",  # Linux
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",  # Linux 全量回退
)


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency). Existing env vars win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _get(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _as_bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _as_list(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


@dataclass(frozen=True)
class Settings:
    # ComfyUI upstream
    comfyui_url: str = "http://127.0.0.1:8188"
    # Workflow resolution: "userdata" (fetch from ComfyUI user dir) or "file" (local JSON)
    workflow_source: str = "userdata"
    workflow_file: str = "video_minimax_h3_t2v_me.json"
    workflow_i2v_file: str = "video_minimax_h3_i2v_image_to_vedio.json"
    workflow_local_path: Path = field(default_factory=lambda: PROJECT_ROOT / "workflows" / "video_minimax_h3_t2v_me.json")
    workflow_refresh_seconds: float = 600.0
    # Gateway
    api_keys: tuple[str, ...] = ()
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    cors_origins: tuple[str, ...] = ("*",)
    log_level: str = "INFO"
    # Job execution
    poll_interval_seconds: float = 2.0
    job_timeout_seconds: float = 3600.0
    queue_miss_limit: int = 10
    # Gateway-wide generation concurrency (1 = serial queue, avoids GPU OOM pile-up)
    max_concurrent_jobs: int = 1
    allow_interrupt_on_timeout: bool = False
    webhook_timeout_seconds: float = 10.0
    # Identity used when talking to ComfyUI over websocket
    client_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # Poem-video app: media tools & recitation
    ffmpeg_bin: str = ""
    ffprobe_bin: str = ""
    poem_voice: str = "male-warm"
    poem_max_scenes: int = 8
    # Qwen (DashScope OpenAI-compatible) storyboard generation
    qwen_api_key: str = ""
    qwen_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model: str = "qwen-plus"
    poem_use_llm: bool = True
    # Qwen-Audio-TTS (Bailian) recitation; uses the same API key
    qwen_tts_model: str = "qwen-audio-3.1-tts-flash"
    qwen_tts_endpoint: str = (
        "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
    )
    # Fallback instruction for scenes Qwen wrote no recitation instruction for
    poem_tts_instruction: str = (
        "请用标准普通话自然地朗读这句古诗，语气平和舒缓，像平常轻声读诗一样。"
    )
    # Qwen reads the whole poem and writes each scene's recitation instruction
    # and emotion tag (needs POEM_USE_LLM and the API key)
    poem_recitation_llm: bool = True
    # Scene subtitles: font file for the poem line; empty = the first installed
    # one from _SUBTITLE_FONTS
    poem_subtitle_font: str = ""

    @classmethod
    def load(cls, env_file: Path | None = None) -> "Settings":
        _load_dotenv(env_file or PROJECT_ROOT / ".env")
        data_dir = Path(_get("DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
        local_path = Path(_get("WORKFLOW_LOCAL_FILE", str(PROJECT_ROOT / "workflows" / "video_minimax_h3_t2v_me.json"))).expanduser()
        return cls(
            comfyui_url=_get("COMFYUI_URL", "http://192.168.0.106:8188").rstrip("/"),
            workflow_source=_get("WORKFLOW_SOURCE", "userdata").lower(),
            workflow_file=_get("WORKFLOW_FILE", "video_minimax_h3_t2v_me.json"),
            workflow_i2v_file=_get("WORKFLOW_I2V_FILE", "video_minimax_h3_i2v_image_to_vedio.json"),
            workflow_local_path=local_path,
            workflow_refresh_seconds=float(_get("WORKFLOW_REFRESH_SECONDS", "600")),
            api_keys=_as_list(_get("API_KEYS", "")),
            data_dir=data_dir,
            cors_origins=_as_list(_get("CORS_ORIGINS", "*")) or ("*",),
            log_level=_get("LOG_LEVEL", "INFO").upper(),
            poll_interval_seconds=float(_get("POLL_INTERVAL_SECONDS", "2")),
            job_timeout_seconds=float(_get("JOB_TIMEOUT_SECONDS", "3600")),
            queue_miss_limit=int(_get("QUEUE_MISS_LIMIT", "10")),
            max_concurrent_jobs=max(1, int(_get("MAX_CONCURRENT_JOBS", "1"))),
            allow_interrupt_on_timeout=_as_bool(_get("ALLOW_INTERRUPT_ON_TIMEOUT", "false")),
            webhook_timeout_seconds=float(_get("WEBHOOK_TIMEOUT_SECONDS", "10")),
            ffmpeg_bin=_get("FFMPEG_BIN", ""),
            ffprobe_bin=_get("FFPROBE_BIN", ""),
            poem_voice=_get("POEM_VOICE", "male-warm"),
            poem_max_scenes=int(_get("POEM_MAX_SCENES", "8")),
            qwen_api_key=_get("DASHSCOPE_API_KEY", "") or _get("QWEN_API_KEY", ""),
            qwen_base_url=_get("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/"),
            qwen_model=_get("QWEN_MODEL", "qwen-plus"),
            poem_use_llm=_as_bool(_get("POEM_USE_LLM", "true"), True),
            qwen_tts_model=_get("QWEN_TTS_MODEL", "qwen-audio-3.1-tts-flash"),
            qwen_tts_endpoint=_get(
                "QWEN_TTS_ENDPOINT",
                "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer",
            ),
            poem_tts_instruction=_get(
                "POEM_TTS_INSTRUCTION",
                "请用标准普通话自然地朗读这句古诗，语气平和舒缓，像平常轻声读诗一样。",
            ),
            poem_recitation_llm=_as_bool(_get("POEM_RECITATION_LLM", "true"), True),
            poem_subtitle_font=_get("POEM_SUBTITLE_FONT", ""),
        )

    @property
    def subtitle_fonts(self) -> list[str]:
        """Ordered font candidates for scene subtitles.

        The elegant serif font is tried first; when it lacks a rare character
        the later full-coverage fonts take over. A font set via
        POEM_SUBTITLE_FONT is tried first, then the system fallbacks.
        """
        installed = [p for p in _SUBTITLE_FONTS if Path(p).is_file()]
        if self.poem_subtitle_font and self.poem_subtitle_font not in installed:
            return [self.poem_subtitle_font] + installed
        return installed

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def poem_outputs_dir(self) -> Path:
        return self.data_dir / "poem_outputs"

    @property
    def workflow_registry(self) -> dict[str, str]:
        """Logical workflow name -> workflow file name."""
        return {"t2v": self.workflow_file, "i2v": self.workflow_i2v_file}

    def local_workflow_path(self, filename: str) -> Path:
        if filename == self.workflow_file:
            return self.workflow_local_path
        return self.workflow_local_path.parent / filename

    @property
    def db_path(self) -> Path:
        return self.data_dir / "gateway.sqlite3"

    @property
    def ws_url(self) -> str:
        scheme = "wss" if self.comfyui_url.startswith("https") else "ws"
        host = self.comfyui_url.split("://", 1)[-1]
        return f"{scheme}://{host}/ws?clientId={self.client_id}"
