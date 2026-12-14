"""Unit tests for Qwen storyboard parsing, coverage validation and the call."""

from __future__ import annotations

import asyncio
import json

import pytest

from app import llm
from app.llm import (
    LLMError,
    Shot,
    align_segments,
    auto_scene_count,
    balance_segments,
    balanced_split,
    generate_recitations,
    generate_storyboard,
    merge_short_segments,
    parse_recitations,
    parse_segments,
    parse_shots,
    scene_bounds,
    segment_poem,
    spoken_length,
    validate_coverage,
)

POEM = "床前明月光，疑是地上霜。"
# A two-couplet poem: segmentation needs the whole poem, not one line.
FULL_POEM = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"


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


# -- semantic segmentation -----------------------------------------------------
def test_segment_prompt_guides_semantics_and_length():
    assert "通读全诗" in llm.SEGMENT_SYSTEM_PROMPT
    assert "6-27 字" in llm.SEGMENT_SYSTEM_PROMPT
    assert "一联" in llm.SEGMENT_SYSTEM_PROMPT
    assert "漏字" in llm.SEGMENT_SYSTEM_PROMPT


def test_parse_segments_accepts_dicts_and_strings():
    content = json.dumps(
        {"shots": [{"text": "床前明月光，"}, "疑是地上霜。"]},
        ensure_ascii=False,
    )
    assert parse_segments(content) == ["床前明月光，", "疑是地上霜。"]


def test_parse_segments_strips_code_fence():
    content = "```json\n" + json.dumps(
        {"shots": [{"text": "床前明月光，疑是地上霜。"}]}, ensure_ascii=False
    ) + "\n```"
    assert parse_segments(content) == ["床前明月光，疑是地上霜。"]


def test_parse_segments_merges_overflow_into_last():
    content = json.dumps({"shots": [f"第{i}句。" for i in range(5)]}, ensure_ascii=False)
    segments = parse_segments(content, max_segments=3)
    assert len(segments) == 3
    assert segments[-1] == "第2句。第3句。第4句。"


def test_parse_segments_rejects_empty_reply():
    with pytest.raises(LLMError):
        parse_segments(json.dumps({"shots": []}))


def test_scene_bounds_follow_clip_length():
    # a couplet is one scene; a long poem needs several, never more than the cap
    assert scene_bounds("床前明月光，疑是地上霜。", 8) == (1, 2)
    long_poem = "床前明月光，疑是地上霜。" * 5
    assert scene_bounds(long_poem, 8) == (2, 8)
    assert scene_bounds(long_poem, 3) == (2, 3)


def test_auto_scene_count_grows_with_the_poem():
    # short poems keep the default; a long one gets as many scenes as it takes
    # for no scene to recite more than one clip can hold
    assert auto_scene_count("床前明月光，疑是地上霜。") == 8
    long_poem = "床前明月光，疑是地上霜。" * 78  # 780 spoken chars
    assert auto_scene_count(long_poem) == 29
    # the cap of the request model is never exceeded
    huge = "床前明月光，疑是地上霜。" * 200
    assert auto_scene_count(huge) == 32


def test_align_segments_restores_original_text():
    # the model dropped the punctuation; the split points are kept, the poem
    # characters (and punctuation) come from the original text
    aligned = align_segments(FULL_POEM, ["床前明月光疑是地上霜", "举头望明月低头思故乡"])
    assert aligned == ["床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]


def test_align_segments_rejects_incomplete_split():
    assert align_segments(FULL_POEM, ["床前明月光，"]) is None
    assert align_segments(
        FULL_POEM, ["床前明月光，", "疑是地上霜。", "多出来的字"]
    ) is None


def test_align_segments_rejects_reworded_split():
    # same lengths, different verse: the poem must not be rewritten
    assert align_segments(
        FULL_POEM, ["床前明月光疑是地上霜", "举头望明月低头思故人"]
    ) is None


def test_align_segments_tolerates_a_stray_typo_in_a_long_poem():
    # one wrong character in a long poem must not throw away the cut points
    lines = [f"第{i}句床前明月光，疑是地上霜。" for i in range(78)]
    poem = "".join(lines)
    segments = list(lines)
    segments[10] = segments[10].replace("霜", "孀")
    aligned = align_segments(poem, segments)
    assert aligned is not None
    # the user's characters are used, not the model's typo
    assert "孀" not in "".join(aligned)
    assert "".join(aligned) == poem


def test_merge_short_segments_pairs_too_short_scenes():
    # a five-character line alone is a three-second clip with nothing to show
    segments = ["床前明月光，", "疑是地上霜。", "举头望明月，", "低头思故乡。"]
    assert merge_short_segments(segments) == [
        "床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"
    ]


def test_merge_short_segments_keeps_scenes_that_already_fit():
    segments = ["空山新雨后，天气晚来秋。", "明月松间照，"]
    assert merge_short_segments(segments) == segments


def test_balanced_split_covers_the_poem_in_even_scenes():
    poem = "".join(f"第{i}句明月光，疑是地上霜。" for i in range(40))
    scenes = balanced_split(poem, 20)
    assert len(scenes) == 20
    # every character of the poem is still recited, in order
    assert "".join(scenes) == poem
    lengths = [spoken_length(scene) for scene in scenes]
    assert max(lengths) - min(lengths) <= 2 * max(
        spoken_length(f"第{i}句明月光，疑是地上霜。") for i in range(40)
    )


def test_balance_segments_keeps_a_cut_that_fits():
    segments = ["床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]
    assert balance_segments(FULL_POEM, segments, 8) == segments


def test_balance_segments_repairs_an_overflowing_scene():
    # the model spent its scene budget on the opening and dumped the rest
    # of the poem into the last scene: the cut is re-balanced on punctuation
    poem = "".join(f"第{i}句明月光，疑是地上霜。" for i in range(40))
    scenes = balance_segments(poem, [poem[:20], poem[20:40], poem[40:]], 20)
    assert len(scenes) == 20
    assert "".join(scenes) == poem
    # no scene carries a multiple of what one clip can hold
    assert max(spoken_length(scene) for scene in scenes) <= 40


def test_segment_poem_success(monkeypatch):
    payload = {
        "choices": [
            {"message": {"content": json.dumps(
                {"shots": [{"text": "床前明月光，疑是地上霜。"},
                           {"text": "举头望明月，低头思故乡。"}]},
                ensure_ascii=False,
            )}}
        ]
    }
    monkeypatch.setattr(llm.httpx, "AsyncClient", _fake_client(payload))

    async def run():
        return await segment_poem(FULL_POEM, api_key="k")

    assert asyncio.run(run()) == [
        "床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"
    ]


def test_segment_poem_rejects_split_that_misses_the_poem(monkeypatch):
    payload = {
        "choices": [
            {"message": {"content": json.dumps(
                {"shots": [{"text": "床前明月光，"}]},
                ensure_ascii=False,
            )}}
        ]
    }
    monkeypatch.setattr(llm.httpx, "AsyncClient", _fake_client(payload))

    async def run():
        with pytest.raises(LLMError):
            await segment_poem(FULL_POEM, api_key="k")

    asyncio.run(run())


def test_segment_poem_requires_key():
    async def run():
        with pytest.raises(LLMError):
            await segment_poem(FULL_POEM, api_key="")

    asyncio.run(run())


def test_recitation_prompt_reads_the_whole_poem_and_lists_the_emotion_tags():
    prompt = llm.RECITATION_SYSTEM_PROMPT
    assert "通读全诗" in prompt
    assert "普通话" in prompt
    for tag in llm.EMOTION_TAGS:
        assert tag in prompt


def test_recitation_prompt_asks_for_a_restrained_reading():
    # marked stresses and strong emotions make the recitation theatrical
    prompt = llm.RECITATION_SYSTEM_PROMPT
    assert "自然、克制" in prompt
    assert "不要指定重读、拖长或停顿" in prompt
    assert "excited" not in llm.EMOTION_TAGS


def test_parse_recitations_one_per_scene():
    content = json.dumps({"shots": [
        {"instruction": "用普通话朗诵，语气宁静清冷。", "emotion": ""},
        # language added when missing; a bracketed / upper-case tag is accepted
        {"instruction": "语气低回怅惘，‘故乡’放慢。", "emotion": "[SAD]"},
    ]}, ensure_ascii=False)
    plan = parse_recitations(content, 2)
    assert plan[0] == llm.Recitation("用普通话朗诵，语气宁静清冷。", "")
    assert plan[1] == llm.Recitation("用普通话朗诵，语气低回怅惘，‘故乡’放慢。", "sad")


def test_parse_recitations_drops_unknown_emotions_and_caps_length():
    content = json.dumps({"shots": [
        {"instruction": "用普通话" + "啊" * 300, "emotion": "like dracula"},
    ]}, ensure_ascii=False)
    (recitation,) = parse_recitations(content, 1)
    assert recitation.emotion == ""
    assert len(recitation.instruction) == llm.MAX_INSTRUCTION_CHARS


def test_parse_recitations_rejects_a_plan_that_does_not_match_the_scenes():
    content = json.dumps({"shots": [{"instruction": "用普通话朗诵。"}]})
    with pytest.raises(LLMError, match="1 entries for 2 scenes"):
        parse_recitations(content, 2)
    with pytest.raises(LLMError):
        parse_recitations(json.dumps({"shots": [{"instruction": ""}]}), 1)


def test_generate_recitations_sends_poem_scenes_and_durations(monkeypatch):
    sent: list[dict] = []
    payload = {"choices": [{"message": {"content": json.dumps({"shots": [
        {"instruction": "用普通话朗诵，平稳铺陈。", "emotion": "empathetic"},
        {"instruction": "用普通话朗诵，低回怅惘。", "emotion": "sad"},
    ]}, ensure_ascii=False)}}]}

    class _Client(_fake_client(payload)):
        async def post(self, url, json=None, headers=None):
            sent.append(json)
            return _FakeResp(payload)

    monkeypatch.setattr(llm.httpx, "AsyncClient", _Client)
    scenes = ["床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]

    async def run():
        return await generate_recitations(
            FULL_POEM, scenes, durations=[5.0, 6.0], api_key="k"
        )

    plan = asyncio.run(run())
    assert [r.emotion for r in plan] == ["empathetic", "sad"]
    user = sent[0]["messages"][1]["content"]
    assert FULL_POEM in user
    assert "1. 「床前明月光，疑是地上霜。」（朗读 10 字，约 5 秒内读完）" in user
    assert "约 6 秒内读完" in user


def test_generate_recitations_requires_key():
    async def run():
        with pytest.raises(LLMError):
            await generate_recitations(FULL_POEM, [FULL_POEM], api_key="")

    asyncio.run(run())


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
