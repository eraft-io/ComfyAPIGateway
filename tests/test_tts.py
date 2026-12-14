from __future__ import annotations

import json

import httpx
import pytest

from app import tts

AUDIO_URL = "https://oss.example.com/recite.mp3"


def _transport(
    submit_status: int,
    calls: list,
    audio: bytes = b"mp3",
    download_failures: int = 0,
) -> httpx.MockTransport:
    """Fake Bailian: `download_failures` downloads answer 502 before succeeding."""
    downloads = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal downloads
        calls.append(request)
        if request.url.path.endswith("SpeechSynthesizer"):
            if submit_status != 200:
                return httpx.Response(
                    submit_status, json={"code": "InvalidParameter", "message": "bad voice"}
                )
            return httpx.Response(
                200, json={"output": {"audio": {"url": AUDIO_URL}, "finish_reason": "stop"}}
            )
        downloads += 1
        if downloads <= download_failures:
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(200, content=audio)

    return httpx.MockTransport(handler)


def test_synthesize_sends_voice_and_instruction(tmp_path):
    calls: list = []
    out = tmp_path / "s0.mp3"

    async def run():
        return await tts.synthesize(
            "落霞与孤鹜齐飞，秋水共长天一色。",
            out,
            "male-warm",
            api_key="secret-key",
            transport=_transport(200, calls),
        )

    assert _run(run()) == out
    assert out.read_bytes() == b"mp3"

    submit, download = calls
    body = json.loads(submit.content)
    assert body["model"] == "qwen-audio-3.1-tts-flash"
    assert body["input"]["text"] == "落霞与孤鹜齐飞，秋水共长天一色。"
    # the default voice key resolves to Bailian's poetry-recitation voice
    assert body["input"]["voice"] == "longjin_v3.1"
    assert body["input"]["instruction"] == tts.DEFAULT_INSTRUCTION
    assert submit.headers["Authorization"] == "Bearer secret-key"
    # the finished audio is downloaded from the URL Bailian returned
    assert str(download.url) == AUDIO_URL


def test_synthesize_voice_and_instruction_overrides(tmp_path):
    calls: list = []

    async def run():
        return await tts.synthesize(
            "床前明月光。",
            tmp_path / "a.mp3",
            "libai_v3.1",
            api_key="k",
            instruction=None,
            transport=_transport(200, calls),
        )

    _run(run())
    body = json.loads(calls[0].content)
    # a Bailian voice ID is passed through as-is; no instruction field without one
    assert body["input"]["voice"] == "libai_v3.1"
    assert "instruction" not in body["input"]


def test_synthesize_puts_the_emotion_tag_in_front_of_the_text(tmp_path):
    calls: list = []

    async def run(emotion):
        return await tts.synthesize(
            "举头望明月，低头思故乡。",
            tmp_path / "a.mp3",
            api_key="k",
            instruction="用普通话朗诵，语气低回怅惘。",
            emotion=emotion,
            transport=_transport(200, calls),
        )

    _run(run("sad"))
    body = json.loads(calls[0].content)
    assert body["input"]["text"] == "[sad]举头望明月，低头思故乡。"
    assert body["input"]["instruction"] == "用普通话朗诵，语气低回怅惘。"
    # a tag Bailian does not know (or none at all) leaves the text untouched
    calls.clear()
    _run(run("like dracula"))
    assert json.loads(calls[0].content)["input"]["text"] == "举头望明月，低头思故乡。"


def test_default_instruction_does_not_ask_for_a_slow_pace():
    # a slow recitation is sped up to fit its clip, which flattens it
    assert "稍慢" not in tts.DEFAULT_INSTRUCTION
    assert "普通话" in tts.DEFAULT_INSTRUCTION
    # asking for cadence makes the voice over-act
    assert "抑扬顿挫" not in tts.DEFAULT_INSTRUCTION


def test_resolve_voice():
    assert tts.resolve_voice(None) == "longjin_v3.1"
    assert tts.resolve_voice("male-poet") == "libai_v3.1"
    assert tts.resolve_voice("自定义音色ID") == "自定义音色ID"


def test_synthesize_without_api_key(tmp_path):
    async def run():
        await tts.synthesize("床前明月光。", tmp_path / "a.mp3", api_key="")

    with pytest.raises(tts.TTSError, match="DASHSCOPE_API_KEY not configured"):
        _run(run())
    assert not (tmp_path / "a.mp3").exists()


def test_rejected_request_is_not_retried(tmp_path):
    calls: list = []

    async def run():
        await tts.synthesize(
            "床前明月光。", tmp_path / "a.mp3", api_key="k",
            transport=_transport(400, calls),
        )

    with pytest.raises(tts.TTSError, match="400.*InvalidParameter.*bad voice"):
        _run(run())
    assert len(calls) == 1
    assert not (tmp_path / "a.mp3").exists()


def test_transient_failure_is_retried(tmp_path, monkeypatch):
    # do not slow the test down with the backoff between the attempts
    monkeypatch.setattr(tts.asyncio, "sleep", _no_sleep)
    calls: list = []

    async def run():
        return await tts.synthesize(
            "床前明月光。", tmp_path / "a.mp3", api_key="k",
            transport=_transport(503, calls, audio=b""),
        )

    with pytest.raises(tts.TTSError, match="request error 503"):
        _run(run())
    assert len(calls) == tts._ATTEMPTS


def test_failed_audio_download_is_retried(tmp_path, monkeypatch):
    # the file server answered 502 once (seen in production); the synthesis
    # itself must not be submitted again
    monkeypatch.setattr(tts.asyncio, "sleep", _no_sleep)
    calls: list = []
    out = tmp_path / "a.mp3"

    async def run():
        return await tts.synthesize(
            "床前明月光。", out, api_key="k",
            transport=_transport(200, calls, download_failures=1),
        )

    assert _run(run()) == out
    assert out.read_bytes() == b"mp3"
    assert len(calls) == 3  # 1 submit + 2 downloads


def test_audio_download_gives_up_after_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(tts.asyncio, "sleep", _no_sleep)
    calls: list = []

    async def run():
        await tts.synthesize(
            "床前明月光。", tmp_path / "a.mp3", api_key="k",
            transport=_transport(200, calls, download_failures=99),
        )

    with pytest.raises(tts.TTSError, match="audio download error 502"):
        _run(run())
    assert len(calls) == 1 + tts._ATTEMPTS
    assert not (tmp_path / "a.mp3").exists()


def test_empty_audio_is_an_error(tmp_path):
    calls: list = []

    async def run():
        await tts.synthesize(
            "床前明月光。", tmp_path / "a.mp3", api_key="k",
            transport=_transport(200, calls, audio=b""),
        )

    with pytest.raises(tts.TTSError, match="empty audio"):
        _run(run())


async def _no_sleep(seconds: float) -> None:
    return None


def _run(coro):
    import asyncio

    return asyncio.run(coro)
