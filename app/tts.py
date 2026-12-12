"""Text-to-speech generation using Alibaba Cloud Model Studio (Bailian) Qwen-Audio-TTS.

Recites a poem line with a natural-language instruction, so the emotion and
pace of the recitation can be controlled. It uses the same DASHSCOPE_API_KEY as
the storyboard prompts and replaces edge-tts, which depends on a connection to
Microsoft's speech service.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen-audio-3.1-tts-flash"
DEFAULT_ENDPOINT = (
    "https://dashscope.aliyuncs.com/api/v1/services/audio/tts/SpeechSynthesizer"
)

# How a poem line is recited. Bailian controls emotion and pace through this
# natural-language instruction.
DEFAULT_INSTRUCTION = "请用标准普通话深情朗诵这句诗，语速稍慢，抑扬顿挫，饱含感情。"

# Default voice: one of the voices Bailian lists for poetry recitation
DEFAULT_VOICE = "male-warm"

# voice key (poem.VOICE_OPTIONS) -> Bailian voice ID
VOICE_MAP: dict[str, str] = {
    "male-warm": "longjin_v3.1",  # 龙津：优雅、温润
    "male-poet": "libai_v3.1",  # 李白：古代诗仙
    "male-deep": "longxiaocheng_v3.1",  # 龙小诚：磁性、低音
    "female-soft": "longyuan_v3.1",  # 龙媛：温暖治愈
    "female-clear": "longmiao_v3.1",  # 龙妙：抑扬顿挫
}

# Transient failures (network errors, 429, 5xx) are retried this many times.
_ATTEMPTS = 3


class TTSError(RuntimeError):
    """Raised when Bailian could not synthesize the recitation."""


def resolve_voice(voice: str | None) -> str:
    """Map a voice key to a Bailian voice ID; unknown values are used as-is."""
    return VOICE_MAP.get(voice or "", voice or VOICE_MAP[DEFAULT_VOICE])


async def synthesize(
    text: str,
    output_path: str | Path,
    voice: str | None = None,
    *,
    api_key: str = "",
    model: str = DEFAULT_MODEL,
    endpoint: str = DEFAULT_ENDPOINT,
    instruction: str | None = DEFAULT_INSTRUCTION,
    timeout: float = 60.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Path:
    """Synthesize text to speech and save it as MP3.

    Args:
        text: Poem line to recite
        output_path: Path of the MP3 file
        voice: Voice key (e.g., "male-warm") or a Bailian voice ID
        api_key: Bailian API key (DASHSCOPE_API_KEY)
        model: Speech synthesis model ID
        endpoint: URL of the Bailian speech synthesizer service
        instruction: Natural-language instruction for emotion and pace
        timeout: Timeout of each HTTP request in seconds
        transport: Optional HTTP transport (used by tests)

    Returns:
        Path of the generated MP3 file
    """
    if not api_key:
        raise TTSError(
            "DASHSCOPE_API_KEY not configured: cannot synthesize the recitation"
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "model": model,
        "input": {
            "text": text,
            "voice": resolve_voice(voice),
            "format": "mp3",
            "sample_rate": 24000,
        },
    }
    if instruction:
        payload["input"]["instruction"] = instruction
    headers = {"Authorization": f"Bearer {api_key}"}
    logger.info(
        "TTS synthesizing: model=%s, voice=%s, text=%r",
        model,
        payload["input"]["voice"],
        text[:50],
    )

    async with httpx.AsyncClient(timeout=timeout, transport=transport) as http:
        url = await _submit(http, endpoint, headers, payload)
        audio = await _download(http, url)

    if not audio:
        raise TTSError("Bailian TTS returned an empty audio file")
    output_path.write_bytes(audio)
    logger.info("TTS completed: %s", output_path)
    return output_path


async def _submit(
    http: httpx.AsyncClient,
    endpoint: str,
    headers: dict[str, str],
    payload: dict,
) -> str:
    """Submit the synthesis; returns the URL of the finished audio."""
    resp = await _request_with_retries(
        "request", lambda: http.post(endpoint, headers=headers, json=payload)
    )
    url = (resp.json().get("output") or {}).get("audio", {}).get("url")
    if not url:
        raise TTSError(f"Bailian TTS returned no audio: {resp.text[:300]}")
    return url


async def _download(http: httpx.AsyncClient, url: str) -> bytes:
    """Download the finished audio.

    The file server occasionally answers 502, so this is retried as well.
    """
    resp = await _request_with_retries("audio download", lambda: http.get(url))
    return resp.content


async def _request_with_retries(
    what: str, request: Callable[[], Awaitable[httpx.Response]]
) -> httpx.Response:
    """Send a request, retrying transient failures (network errors, 429, 5xx)."""
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            resp = await request()
        except httpx.HTTPError as exc:
            if attempt == _ATTEMPTS:
                raise TTSError(f"Bailian TTS {what} failed: {exc}") from exc
            error = str(exc)
        else:
            if resp.status_code < 400:
                return resp
            error = _error_message(what, resp)
            # Any other 4xx is a rejected request: sending it again cannot help
            if attempt == _ATTEMPTS or (
                resp.status_code < 500 and resp.status_code != 429
            ):
                raise TTSError(error)
        logger.warning("TTS %s attempt %d/%d failed: %s", what, attempt, _ATTEMPTS, error)
        await asyncio.sleep(2 * attempt)
    raise TTSError(f"Bailian TTS {what} failed")  # unreachable; satisfies type checkers


def _error_message(what: str, resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        body = {}
    code = body.get("code", "")
    message = body.get("message", resp.text[:200])
    return f"Bailian TTS {what} error {resp.status_code}: {code} {message}".strip()
