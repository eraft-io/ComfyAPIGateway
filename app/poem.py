"""Poem parsing: split a classical Chinese poem into visual scenes, build
scene prompts, estimate recitation duration and assemble the audio directive
that tells MiniMax H3 to recite each line natively (no TTS).
Pure functions, easy to unit test.
"""

from __future__ import annotations

import math
import re

# Sentence-level separators define a "scene" (usually a couplet).
SENTENCE_END = "。！？；;!?"
# Clause-level separators are a fallback when no sentence punctuation exists.
CLAUSE_END = "，、,：:"

# No art style is imposed by default: the "free" template follows the storyboard
# house style — one continuous shot description with a camera timeline and a
# closing look/atmosphere summary. Look & feel is left to the generator.
STYLE_TEMPLATES: dict[str, str] = {
    "free": (
        "与「{line}」意境相符的具体场景：先交代时间、地点与看得见的景物、人物和动作；"
        "镜头以中景起幅，缓慢微推靠近主体，运镜克制平稳，避免大幅变焦、快速平移或旋转环绕；"
        "3D现代动画风格，高精度渲染，人物与景物具备写实材质与细腻纹理，电影级光影，运镜平稳舒缓；"
        "画面中不要出现任何文字、字幕或水印"
    ),
}
DEFAULT_STYLE = "free"

# Recitation voice options (value, UI label, description used inside the prompt).
# MiniMax H3 generates the audio natively, so a voice is described in words.
VOICE_OPTIONS: list[tuple[str, str, str]] = [
    ("male-warm", "男声 · 温润深情", "温润深情的男声"),
    ("male-poet", "男声 · 古代诗仙", "古代诗仙般豪放洒脱的男声"),
    ("male-deep", "男声 · 浑厚沉稳", "浑厚沉稳的男声"),
    ("female-soft", "女声 · 柔和舒缓", "柔和舒缓的女声"),
    ("female-clear", "女声 · 清亮悠远", "清亮悠远的女声"),
]
DEFAULT_VOICE = "male-warm"
_VOICE_DESC = {value: desc for value, _label, desc in VOICE_OPTIONS}


# Punctuation/space stripped when estimating how long a line takes to recite.
_NON_SPOKEN = re.compile(r"[\s，、,。！？；;!?：:…—\-·]")


def _join_group(group: list[str]) -> str:
    out = ""
    for piece in group:
        if out and out[-1] not in SENTENCE_END + CLAUSE_END:
            out += "，"
        out += piece
    return out


def _merge_to(segments: list[str], n: int) -> list[str]:
    """Evenly merge segments into at most n groups, preserving order."""
    total = len(segments)
    base, rem = divmod(total, n)
    groups: list[str] = []
    idx = 0
    for i in range(n):
        size = base + (1 if i < rem else 0)
        groups.append(_join_group(segments[idx : idx + size]))
        idx += size
    return groups


def split_poem(text: str, max_scenes: int = 8) -> list[str]:
    """Split a poem into scene lines on punctuation.

    Primary split is by sentence-ending punctuation; if that yields a single
    segment, fall back to clause separators / newlines. The result is capped at
    ``max_scenes`` by merging adjacent lines.

    This is only the placeholder cut shown right after submitting; before the
    first scene is generated the poem is re-cut semantically by the model (see
    :func:`app.llm.segment_poem`), so no semantic decisions belong here.
    """
    if not text or not text.strip():
        return []
    cleaned = text.strip()
    parts = re.split(r"(?<=[。！？；;!?])", cleaned)
    segments = [p.strip() for p in parts if p.strip()]
    if len(segments) <= 1:
        raw = segments[0] if segments else cleaned
        sub = re.split(r"[，、,\n：:]+", raw)
        sub = [s.strip() for s in sub if s.strip()]
        if len(sub) > 1:
            segments = sub
    if max_scenes > 0 and len(segments) > max_scenes:
        segments = _merge_to(segments, max_scenes)
    return segments


def scene_prompt(line: str, style: str = DEFAULT_STYLE) -> str:
    """Build a text-to-video prompt describing the scene's artistic conception.

    Unknown styles fall back to the free-style template (no art style imposed).
    """
    template = STYLE_TEMPLATES.get(style, STYLE_TEMPLATES[DEFAULT_STYLE])
    return template.format(line=line.strip())


def voice_description(voice: str | None = None) -> str:
    """Resolve a voice key to a spoken-language description for the prompt.

    Unknown values are treated as a free-text description so callers can pass
    e.g. "苍老沙哑的男声" directly.
    """
    if not voice:
        return _VOICE_DESC[DEFAULT_VOICE]
    return _VOICE_DESC.get(voice, voice)


def audio_directive(text: str, voice: str | None = None) -> str:
    """Build the ``Audio:`` line that makes MiniMax H3 recite ``text`` natively."""
    desc = voice_description(voice)
    line = (text or "").strip()
    return (
        f"Audio: {desc}，用标准普通话深情、清晰地朗读下面这句诗，逐字完整读出，"
        "不增字、不漏字、不改字、不翻译、不换语种。"
        "只能朗读这句诗本身，除它以外不得出现任何其他说话内容——"
        "不要解说、不要旁白、不要念标题、不要复述提示词、不要自言自语、不要重复；"
        "语速舒缓，字正腔圆，无背景音乐、无环境音效、无旁白解说。"
        f"需要朗读的诗句：「{line}」"
    )


def estimate_duration(
    text: str,
    chars_per_sec: float = 3.0,
    min_s: int = 3,
    max_s: int = 10,
    buffer_s: float = 1.0,
) -> int:
    """Estimate the video seconds needed to recite ``text`` (no TTS available).

    Counts spoken characters (punctuation/space excluded), assumes a slow poetic
    pace of ``chars_per_sec``, adds a small buffer and clamps to [min_s, max_s].
    """
    spoken = _NON_SPOKEN.sub("", text or "")
    n = len(spoken)
    if n == 0:
        return min_s
    seconds = n / chars_per_sec + buffer_s
    return max(min_s, min(max_s, math.ceil(seconds)))


def build_prompt(line: str, style: str = DEFAULT_STYLE, voice: str | None = None) -> str:
    """Full H3 prompt: visual scene description + native recitation directive."""
    return f"{scene_prompt(line, style)}。\n\n{audio_directive(line, voice)}"


def derive_title(poem: str, title: str | None = None) -> str:
    if title and title.strip():
        return title.strip()
    lines = split_poem(poem, max_scenes=1)
    if lines:
        return lines[0][:12]
    return "古诗词视频"