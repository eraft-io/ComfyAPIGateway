"""Unit tests for Qwen storyboard parsing, coverage validation and the call."""

from __future__ import annotations

import asyncio
import json

import pytest

from app import llm
from app.llm import LLMError, Shot, generate_storyboard, parse_shots, validate_coverage

POEM = "床前明月光，疑是地上霜。"


def test_system_prompt_fixes_3d_modern_animation_style():
    # All shots must use "3D现代动画" style; no other style is allowed
    assert "3D现代动画" in llm.SYSTEM_PROMPT
    # Explicitly forbids non-3D-modern styles
    assert "水墨" in llm.SYSTEM_PROMPT  # mentioned in the forbidden list
    assert "严禁" in llm.SYSTEM_PROMPT


def test_system_prompt_requires_unified_style():
    # The model must pick ONE style and apply it to every shot; per-shot style
    # divergence is explicitly forbidden.
    assert "全组统一" in llm.SYSTEM_PROMPT
    assert "顶层全局字段" in llm.SYSTEM_PROMPT
    assert "严禁各镜头风格不一致" in llm.SYSTEM_PROMPT


def test_system_prompt_requires_shot_timeline_style():
    # prompts must narrate a concrete camera timeline, not abstract mood words
    assert "运镜" in llm.SYSTEM_PROMPT
    assert "缓推" in llm.SYSTEM_PROMPT
    assert "时间线" in llm.SYSTEM_PROMPT
    # camera motion must be restrained to avoid dizzying movement
    assert "旋转环绕" in llm.SYSTEM_PROMPT


def test_parse_shots_basic():
    # Top-level style is applied uniformly to ALL shots — no per-shot divergence.
    content = json.dumps(
        {"style": "写实电影", "shots": [
            {"text": "床前明月光，", "prompt": "月光洒在床前"},
            {"text": "疑是地上霜。", "prompt": "地上如霜的清冷"},
        ]},
        ensure_ascii=False,
    )
    shots = parse_shots(content)
    assert len(shots) == 2
    assert shots[0].text == "床前明月光，"
    assert shots[0].style == "写实电影"
    assert shots[1].style == "写实电影"


def test_parse_shots_legacy_per_shot_style_fallback():
    # When no top-level style is present, fall back to per-shot style (legacy).
    content = json.dumps(
        {"shots": [
            {"text": "床前明月光，", "prompt": "月光洒在床前", "style": "水墨"},
            {"text": "疑是地上霜。", "prompt": "地上如霜的清冷", "style": "写意"},
        ]},
        ensure_ascii=False,
    )
    shots = parse_shots(content)
    assert shots[0].style == "水墨"
    assert shots[1].style == "写意"


def test_parse_shots_global_style_overrides_per_shot():
    # Top-level style wins even if each shot also carries a different style.
    content = json.dumps(
        {"style": "写实电影", "shots": [
            {"text": "床前明月光，", "prompt": "月光洒在床前", "style": "水墨"},
            {"text": "疑是地上霜。", "prompt": "地上如霜的清冷", "style": "写意"},
        ]},
        ensure_ascii=False,
    )
    shots = parse_shots(content)
    assert shots[0].style == "写实电影"
    assert shots[1].style == "写实电影"


def test_parse_shots_strips_code_fence():
    content = "```json\n" + json.dumps(
        {"style": "写实电影",
         "shots": [{"text": "床前明月光，疑是地上霜。", "prompt": "p"}]},
        ensure_ascii=False,
    ) + "\n```"
    shots = parse_shots(content)
    assert len(shots) == 1
    assert shots[0].style == "写实电影"


def test_parse_shots_skips_incomplete_items():
    content = json.dumps(
        {"shots": [
            {"text": "", "prompt": "no text"},
            {"text": "床前明月光，疑是地上霜。", "prompt": ""},
            {"text": "床前明月光，疑是地上霜。", "prompt": "ok"},
        ]},
        ensure_ascii=False,
    )
    shots = parse_shots(content)
    assert len(shots) == 1


def test_parse_shots_merges_overflow_into_last():
    content = json.dumps(
        {"shots": [
            {"text": f"第{i}句。", "prompt": f"p{i}", "style": "水墨"} for i in range(6)
        ]},
        ensure_ascii=False,
    )
    shots = parse_shots(content, max_shots=3)
    assert len(shots) == 3
    # overflowed texts preserved in the merged tail
    assert "第3句" in shots[-1].text and "第5句" in shots[-1].text


def test_parse_shots_invalid_json_raises():
    with pytest.raises(LLMError):
        parse_shots("not json at all")


def test_parse_shots_no_shots_raises():
    with pytest.raises(LLMError):
        parse_shots(json.dumps({"shots": []}))


def test_validate_coverage_ignores_whitespace():
    shots = [Shot(text="床前明月光，\n", prompt="a"), Shot(text=" 疑是地上霜。", prompt="b")]
    validate_coverage(POEM, shots)  # no raise


def test_validate_coverage_mismatch_raises():
    shots = [Shot(text="床前明月光，", prompt="a")]
    with pytest.raises(LLMError):
        validate_coverage(POEM, shots)


class _FakeResp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        return None

    def json(self):
        return self._data


def _fake_client(payload):
    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json=None, headers=None):
            return _FakeResp(payload)

    return _Client


def test_generate_storyboard_requires_key():
    async def run():
        with pytest.raises(LLMError):
            await generate_storyboard(POEM, api_key="")

    asyncio.run(run())


def test_generate_storyboard_rejects_empty_poem():
    async def run():
        with pytest.raises(LLMError):
            await generate_storyboard("  ", api_key="k")

    asyncio.run(run())


def test_generate_storyboard_success(monkeypatch):
    payload = {
        "choices": [
            {"message": {"content": json.dumps(
                {"style": "写实电影", "shots": [
                    {"text": "床前明月光，", "prompt": "月光如水洒落床前"},
                    {"text": "疑是地上霜。", "prompt": "清冷似霜的地面"},
                ]},
                ensure_ascii=False,
            )}}
        ]
    }
    monkeypatch.setattr(llm.httpx, "AsyncClient", _fake_client(payload))

    async def run():
        return await generate_storyboard(POEM, api_key="k")

    shots = asyncio.run(run())
    assert len(shots) == 2
    assert shots[0].prompt == "月光如水洒落床前"


def test_generate_storyboard_coverage_failure_raises(monkeypatch):
    payload = {
        "choices": [
            {"message": {"content": json.dumps(
                {"shots": [{"text": "床前明月光，", "prompt": "只覆盖了一半", "style": "水墨"}]},
                ensure_ascii=False,
            )}}
        ]
    }
    monkeypatch.setattr(llm.httpx, "AsyncClient", _fake_client(payload))

    async def run():
        with pytest.raises(LLMError):
            await generate_storyboard(POEM, api_key="k")

    asyncio.run(run())
