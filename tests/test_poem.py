"""Unit tests for poem splitting and scene prompt building."""

from __future__ import annotations

from app.poem import (
    DEFAULT_STYLE,
    DEFAULT_VOICE,
    VOICE_OPTIONS,
    audio_directive,
    build_prompt,
    derive_title,
    estimate_duration,
    scene_prompt,
    split_poem,
    voice_description,
)


def test_split_jingyesi():
    poem = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"
    assert split_poem(poem) == ["床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]


def test_split_empty():
    assert split_poem("") == []
    assert split_poem("   ") == []


def test_split_no_sentence_punct_falls_back_to_clauses():
    assert split_poem("床前明月光，疑是地上霜") == ["床前明月光", "疑是地上霜"]


def test_split_newlines():
    assert split_poem("白日依山尽\n黄河入海流") == ["白日依山尽", "黄河入海流"]


def test_split_caps_max_scenes():
    poem = "。".join(f"第{i}句" for i in range(12)) + "。"
    scenes = split_poem(poem, max_scenes=4)
    assert len(scenes) == 4
    # all original content preserved across merged groups
    assert "第0句" in scenes[0] and "第11句" in scenes[-1]


def test_scene_prompt_follows_shot_timeline_house_style():
    p = scene_prompt("床前明月光")
    assert "床前明月光" in p
    # one continuous shot description: scene -> camera timeline -> look summary
    assert "镜头" in p
    assert "微推" in p
    assert "避免大幅变焦" in p
    assert "3D现代动画风格" in p


def test_scene_prompt_default_is_style_free():
    # no ink-wash (or any preset art style) imposed unless explicitly asked
    p = scene_prompt("床前明月光")
    assert "床前明月光" in p
    assert "水墨" not in p
    assert p == scene_prompt("床前明月光", style=DEFAULT_STYLE)


def test_scene_prompt_unknown_style_defaults_free():
    assert scene_prompt("x", style="nope") == scene_prompt("x", style=DEFAULT_STYLE)


def test_derive_title():
    assert derive_title("床前明月光，疑是地上霜。", None) == "床前明月光，疑是地上霜。"[:12]
    assert derive_title("任意", "静夜思") == "静夜思"


def test_voice_options_shape():
    assert DEFAULT_VOICE in {v for v, _l, _d in VOICE_OPTIONS}
    for value, label, desc in VOICE_OPTIONS:
        assert value and label and desc


def test_voice_description_known_and_default():
    assert voice_description(None) == voice_description(DEFAULT_VOICE)
    assert voice_description("male-warm") == "温润深情的男声"


def test_voice_description_free_text_passthrough():
    # unknown keys are treated as a free-text description
    assert voice_description("苍老沙哑的男声") == "苍老沙哑的男声"


def test_audio_directive_recites_line():
    d = audio_directive("床前明月光", "male-warm")
    assert d.startswith("Audio:")
    assert "床前明月光" in d
    assert "温润深情的男声" in d


def test_estimate_duration_counts_spoken_chars_only():
    # 10 spoken chars -> ceil(10/3 + 1) = 5s
    assert estimate_duration("床前明月光，疑是地上霜。") == 5
    # 5 spoken chars -> ceil(5/3 + 1) = 3s
    assert estimate_duration("床前明月光。") == 3


def test_estimate_duration_clamps_bounds():
    assert estimate_duration("") == 3  # min floor
    assert estimate_duration("。") == 3  # punctuation only -> min floor
    long_line = "字" * 100
    assert estimate_duration(long_line) == 10  # max ceiling


def test_build_prompt_has_visual_then_audio():
    p = build_prompt("床前明月光", voice="male-warm")
    assert p.startswith(scene_prompt("床前明月光"))
    assert "Audio:" in p
    assert p.index("镜头") < p.index("Audio:")