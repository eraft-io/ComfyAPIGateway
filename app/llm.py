"""Qwen (DashScope OpenAI-compatible) storyboard generation for poems.

``segment_poem`` reads the whole poem and decides where one scene ends and the
next begins, following the poem's meaning and a length a single clip can
carry; ``generate_scene_prompt`` then writes the text-to-video prompt of one
scene at a time. ``generate_storyboard`` builds the whole storyboard (cuts and
prompts) in a single reply, which suits short poems. ``generate_recitations``
reads the whole poem once more and writes how each scene is to be recited, so
the separately synthesized lines form one recitation with a coherent arc.
"""

from __future__ import annotations

import difflib
import json
import logging
import math
import re
from dataclasses import dataclass

import httpx

from .tts import EMOTION_TAGS

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"


class LLMError(RuntimeError):
    """Raised when the model is unavailable or returns an unusable storyboard."""


@dataclass
class Shot:
    text: str
    prompt: str
    style: str = ""


@dataclass
class Recitation:
    """How one scene is recited: a TTS instruction and an optional emotion tag."""

    instruction: str
    emotion: str = ""


SYSTEM_PROMPT = (
    "你是顶级的古诗词影像导演。用户给你一首古诗词，你要为每个分镜写一条能直接驱动文生视频模型的长提示词。\n"
    "prompt 写法（必须严格遵守）：\n"
    "1) 一条 prompt 就是一整段连贯的中文描述（150-250 字），像镜头从头到尾播放时的解说；\n"
    "2) 开头交代时间、地点与主体环境，画面里「有什么」必须一目了然：把诗里的意象"
    "（白帝城、彩霞、江水、轻舟、猿群、月光……）全部转成看得见的具体景物；\n"
    "3) 中段按播放顺序描述运镜过程：从中景或近景起幅、镜头以缓慢平稳的方式微推或微移"
    "（缓推/微移/固定/缓拉），运镜幅度要小、速度要慢，禁止大幅变焦、快速平移或旋转环绕；"
    "运镜动作不超过两步，最后停在什么画面上，衔接成一条完整的时间线；\n"
    "4) 结尾收束整体观感：光影、色调、氛围与画质，例如「整个画面光影柔和，色调温暖而梦幻，"
    "充满古典山水的诗意氛围，电影级画质，运镜平稳舒缓」；\n"
    "5) 固定画风：所有分镜必须使用「3D 现代动画风格」——高精度 3D 渲染，人物与景物均具备"
    "写实材质与细腻纹理（皮肤次表面散射、衣物纤维细节、环境光照反射），"
    "整体呈现皮克斯/迪士尼级别的视觉质感；在 style 字段统一写 「3D现代动画」，"
    "并把「3D现代动画风格，高精度渲染，细腻材质质感，电影级光影，运镜平稳舒缓」"
    "这一画风描述融入每条 prompt 的结尾，严禁使用水墨、油画、写实等其他风格，"
    "严禁各镜头风格不一致；\n"
    "6) 分镜数量与切分自定（建议 2-6 个），每镜覆盖连续的诗句，各镜之间景别与场景要有推进。\n"
    "写法示例（只模仿结构与颗粒度，严禁照抄内容）：\n"
    "诗：床前明月光，疑是地上霜。\n"
    "prompt：深夜的乡间木屋，一轮满月悬在窗外，清冷的月光穿过窗格洒进屋内，"
    "在地面铺开一片薄霜似的银白光斑。镜头以中景起幅，缓缓微推靠近床榻，"
    "落在辗转难眠的旅人侧影上，展现他微皱的眉头与被月光照亮的半张脸，画面始终保持稳定。"
    "3D现代动画风格，高精度渲染，细腻材质质感，电影级光影，运镜平稳舒缓。\n"
    "严格只输出 JSON，不要输出任何解释文字或 markdown 代码块。JSON 结构：\n"
    '{"style": "全组统一的画风短语", '
    '"shots": [{"text": "该分镜朗读的原诗文字", '
    '"prompt": "按上述写法写成的完整分镜提示词，结尾须融入同一画风描述"}]}\n'
    "注意：style 是顶层全局字段（不是每条 shot 的字段），整组分镜共用同一个画风，严禁各自不同。\n"
    "硬性要求：\n"
    "- 所有 shots 的 text 按顺序拼接必须恰好等于整首原诗（不增字、不漏字、保持顺序，保留原标点）；\n"
    "- prompt 必须包含具体可见的景物与一条连续完整的运镜时间线，"
    "禁止只写抽象情绪、只列关键词或写成空洞的形容词堆砌；\n"
    "- prompt 只写可见画面，禁止涉及任何音频、朗读、配音、旁白、音乐或音效（朗读音频由系统另行统一生成）；\n"
    "- prompt 中禁止出现文字、字幕、水印、logo。"
)

# Per-scene prompt generation system prompt (for long poems)
SCENE_SYSTEM_PROMPT = (
    "你是顶级的古诗词影像导演。用户给你一句古诗词，你要为它写一条能直接驱动文生视频模型的长提示词。\n"
    "prompt 写法（必须严格遵守）：\n"
    "1) 一条 prompt 就是一整段连贯的中文描述（150-250 字），像镜头从头到尾播放时的解说；\n"
    "2) 开头交代时间、地点与主体环境，画面里「有什么」必须一目了然：把诗句里的意象全部转成看得见的具体景物；\n"
    "3) 中段按播放顺序描述运镜过程：从中景或近景起幅、镜头以缓慢平稳的方式微推或微移"
    "（缓推/微移/固定/缓拉），运镜幅度要小、速度要慢，禁止大幅变焦、快速平移或旋转环绕；"
    "运镜动作不超过两步，最后停在什么画面上；\n"
    "4) 结尾收束整体观感：光影、色调、氛围与画质；\n"
    "5) 画风：使用「3D 现代动画风格」——高精度 3D 渲染，人物与景物均具备写实材质与细腻纹理，"
    "整体呈现皮克斯/迪士尼级别的视觉质感。"
    "把「3D现代动画风格，高精度渲染，细腻材质质感，电影级光影，运镜平稳舒缓」融入 prompt 结尾。\n"
    "写法示例（只模仿结构与颗粒度，严禁照抄内容）：\n"
    "诗句：床前明月光，疑是地上霜。\n"
    "prompt：深夜的乡间木屋，一轮满月悬在窗外，清冷的月光穿过窗格洒进屋内，"
    "在地面铺开一片薄霜似的银白光斑。镜头以中景起幅，缓缓微推靠近床榻，"
    "落在辗转难眠的旅人侧影上，展现他微皱的眉头与被月光照亮的半张脸，画面始终保持稳定。"
    "3D现代动画风格，高精度渲染，细腻材质质感，电影级光影，运镜平稳舒缓。\n"
    "严格只输出 JSON，不要输出任何解释文字或 markdown 代码块。JSON 结构：\n"
    '{"prompt": "按上述写法写成的完整分镜提示词"}\n'
    "硬性要求：\n"
    "- prompt 必须包含具体可见的景物与一条连续完整的运镜时间线；\n"
    "- prompt 只写可见画面，禁止涉及任何音频、朗读、配音、旁白、音乐或音效；\n"
    "- prompt 中禁止出现文字、字幕、水印、logo。"
)


# Semantic segmentation: the model reads the whole poem and decides where one
# scene ends and the next begins. A clip recites roughly 3 characters per
# second and is capped at 10 seconds, so a scene has to stay inside these
# spoken-character bounds to avoid a one-second fragment or an overlong shot.
MIN_SCENE_CHARS = 6
MAX_SCENE_CHARS = 27

SEGMENT_SYSTEM_PROMPT = (
    "你是顶级的古诗词影像导演。用户给你一整首古诗词，你要先通读全诗，"
    "再按诗意把它切成若干连续的分镜；每个分镜对应一段连续的原诗文字，"
    "系统会逐镜生成视频并朗读这段文字。\n"
    "分镜原则（必须严格遵守）：\n"
    "1) 先读懂全诗的脉络：起景、转折、抒情、收束之处最适合作为切分点；"
    "同一个画面或同一层意思不要拆成两镜；\n"
    "2) 长度适中：每个分镜的原诗文字（不含标点）在 6-27 字之间。"
    "短诗以一句或一联（上下两句）为宜；长诗则每镜都要接近 27 字，"
    "否则切不完整个诗；太少画面撑不起来，太多一个镜头装不下；\n"
    "3) 优先在句号、问号、感叹号、分号处切分；"
    "只有整首诗只有一个长句时，才允许在逗号处切分；\n"
    "4) 相邻分镜的景别、场景与情绪要递进，不要把同一画面重复两遍；\n"
    "5) 分镜数量按诗的长短与内容取舍，不要机械均分，也不要超过用户给的上限；\n"
    "6) 必须覆盖全诗：所有分镜拼起来就是整首诗，最后一镜要读到诗的最后一个字；"
    "宁可每镜长一些，也绝不能只切前半首。\n"
    "严格只输出 JSON，不要输出任何解释文字或 markdown 代码块。JSON 结构：\n"
    '{"shots": [{"text": "该分镜朗读的连续原诗文字"}]}\n'
    "硬性要求：所有 shots 的 text 按顺序拼接必须恰好等于整首原诗"
    "（不增字、不漏字、保持顺序，保留原标点）。"
)

# Recitation planning: every scene is synthesized on its own, so the model
# reads the whole poem and writes one instruction per scene that keeps the
# recitation in one tone. Bailian also accepts an emotion tag. The plan asks
# for a plain, restrained reading: marked stresses, drawn-out words and strong
# emotions make the voice over-act.
MAX_INSTRUCTION_CHARS = 100
# Bumped whenever the prompt changes how a recitation sounds: plans written
# in an older style are written again.
RECITATION_STYLE = 2

RECITATION_SYSTEM_PROMPT = (
    "你是古诗词朗诵指导，追求自然、克制的朗读：像一位有修养的人轻声为朋友读诗，"
    "而不是舞台表演或朗诵比赛。用户给你一整首古诗词及其分镜，每个分镜朗读一段连续的原诗，"
    "系统会逐镜单独合成朗诵语音。你要先通读全诗，把握全诗的情感基调，"
    "再为每个分镜写一条朗诵指令，让各镜连起来语气统一、自然连贯。\n"
    "指令写法（必须严格遵守）：\n"
    "1) 以「用普通话」开头，用一句平实的话描述语气，"
    "例如「用普通话自然地朗读，语气平和，带一点淡淡的思念」；\n"
    "2) 情绪要淡：只用「平和」「舒缓」「轻柔」「略带」「淡淡的」这类克制的词，"
    "不要用「激昂」「悲怆」「低回」「深情」「饱含感情」「情感饱满」这类强烈的词；\n"
    "3) 不要指定重读、拖长或停顿的字词，不要要求抑扬顿挫或语调起伏，"
    "停顿顺着标点自然落下即可；只写正面描述，不要写「不要……」；\n"
    "4) 全诗语气基调保持一致，相邻分镜只做轻微变化，结句可以稍稍放缓收住；\n"
    "5) 语速像平常说话一样自然，以用户给出的时长为准，在该时长内从容读完；\n"
    "6) 每条指令不超过 30 个字，只描述声音表现，不要复述诗句，不要涉及画面、音乐或音效。\n"
    "emotion 绝大多数分镜写空字符串；只有全诗基调本身就鲜明时，"
    "才从下列情感标签中选一个，并且各镜用同一个标签："
    + "、".join(f"{tag}（{meaning}）" for tag, meaning in EMOTION_TAGS.items())
    + "。\n"
    "严格只输出 JSON，不要输出任何解释文字或 markdown 代码块。JSON 结构：\n"
    '{"shots": [{"instruction": "该分镜的朗诵指令", "emotion": "情感标签或空字符串"}]}\n'
    "硬性要求：shots 的数量与顺序必须与用户给出的分镜完全一致。"
)

# Characters that are not recited: they do not use up a scene's length.
_UNSPOKEN = re.compile(r"[\s，、,。！？；;!?：:…—\-·“”\"'‘’（）()《》]")


def _normalize(text: str) -> str:
    """Strip all whitespace so coverage comparison ignores line breaks/spaces."""
    return re.sub(r"\s+", "", text or "")


def _validate_coverage(poem: str, texts: list[str]) -> None:
    """Ensure the shot texts concatenate back to the full poem (order & content)."""
    joined = _normalize("".join(texts))
    original = _normalize(poem)
    if joined != original:
        raise LLMError(
            f"storyboard text does not cover the poem exactly "
            f"(got {len(joined)} chars, expected {len(original)})"
        )


def _strip_fences(content: str) -> str:
    """Remove optional ```json ... ``` fencing the model may add."""
    text = (content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_shots(content: str, max_shots: int = 8) -> list[Shot]:
    """Parse the model's JSON reply into Shot objects (merging extras into the last)."""
    text = _strip_fences(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON from model: {exc}") from exc
    raw = data.get("shots") if isinstance(data, dict) else None
    if not isinstance(raw, list) or not raw:
        raise LLMError("model returned no shots")
    # Global style: Qwen decides ONE style for the whole storyboard; every shot
    # inherits it. Per-shot style is kept only as a legacy fallback.
    global_style = ""
    if isinstance(data, dict):
        global_style = str(data.get("style", "") or "").strip()
    shots: list[Shot] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        shot_text = str(item.get("text", "")).strip()
        prompt = str(item.get("prompt", "")).strip()
        if not shot_text or not prompt:
            continue
        style = global_style or str(item.get("style", "") or "").strip()
        shots.append(Shot(text=shot_text, prompt=prompt, style=style))
    if not shots:
        raise LLMError("model returned no usable shots")
    if max_shots > 0 and len(shots) > max_shots:
        # merge the overflow into the last shot so poem coverage is preserved
        head = shots[: max_shots - 1]
        tail = shots[max_shots - 1 :]
        merged = Shot(
            text="".join(s.text for s in tail),
            prompt="；".join(s.prompt for s in tail),
            style=tail[0].style,
        )
        shots = head + [merged]
    return shots


def validate_coverage(poem: str, shots: list[Shot]) -> None:
    """Ensure the shot texts concatenate back to the full poem (order & content)."""
    _validate_coverage(poem, [s.text for s in shots])


def spoken_length(text: str) -> int:
    """Number of recited characters (punctuation and spaces excluded)."""
    return len(_UNSPOKEN.sub("", text or ""))


def auto_scene_count(poem: str, floor: int = 8, cap: int = 32) -> int:
    """Scene count for the "auto" setting.

    ``floor`` is the short-poem default; a long poem needs
    ``ceil(spoken / MAX_SCENE_CHARS)`` scenes so that no scene recites more
    than one clip can hold. A 900-character prose poem therefore gets ~29
    scenes instead of being squeezed into the short-poem default.
    """
    needed = math.ceil(max(1, spoken_length(poem)) / MAX_SCENE_CHARS)
    return max(1, min(cap, max(floor, needed)))


def scene_bounds(poem: str, max_scenes: int = 8) -> tuple[int, int]:
    """Suggested (min, max) number of scenes for a poem.

    Derived from the length a single clip can carry: a scene recites at most
    ``MAX_SCENE_CHARS`` characters and is not worth splitting below
    ``MIN_SCENE_CHARS``. ``max_scenes`` stays a hard cap.
    """
    spoken = max(1, spoken_length(poem))
    cap = max(1, max_scenes)
    low = min(cap, max(1, math.ceil(spoken / MAX_SCENE_CHARS)))
    high = min(cap, max(low, math.ceil(spoken / MIN_SCENE_CHARS)))
    return low, high


def align_segments(poem: str, segments: list[str]) -> list[str] | None:
    """Re-slice ``poem`` at the split points chosen in ``segments``.

    The model often drops or normalises punctuation while splitting; the
    storyboard still has to carry the poem verbatim, so only the number of
    recited characters per segment is taken from the model while every
    character comes from the poem. Returns ``None`` when the segments do not
    cover the poem exactly (too short, too long, or out of order).
    """
    counts = [spoken_length(segment) for segment in segments]
    if not counts or min(counts) <= 0 or sum(counts) != spoken_length(poem):
        return None
    # The recited characters themselves must match too: a rewording or a
    # reordering with the same lengths must be rejected, not silently mapped
    # onto the poem. A stray typo in a long poem is tolerated — the sequence
    # still shows the model echoed the poem instead of inventing another one.
    echoed = _UNSPOKEN.sub("", "".join(segments))
    original = _UNSPOKEN.sub("", poem or "")
    if echoed != original and difflib.SequenceMatcher(
        None, echoed, original, autojunk=False
    ).ratio() < 0.98:
        return None
    cuts: list[int] = []
    total = 0
    for count in counts:
        total += count
        cuts.append(total)
    parts: list[str] = []
    buffer = ""
    spoken = 0
    cut = 0
    # A cut only closes a segment on the next recited character, so the
    # punctuation that ends the previous line stays with that line.
    pending_cut = False
    for char in poem.strip():
        if pending_cut and not _UNSPOKEN.match(char):
            parts.append(buffer.strip())
            buffer = ""
            pending_cut = False
        buffer += char
        if _UNSPOKEN.match(char):
            continue
        spoken += 1
        if cut < len(cuts) and spoken == cuts[cut]:
            cut += 1
            pending_cut = True
    if buffer.strip():
        if parts and not pending_cut:
            parts[-1] += buffer.strip()
        else:
            parts.append(buffer.strip())
    return parts if len(parts) == len(counts) else None


def merge_short_segments(segments: list[str]) -> list[str]:
    """Pair up adjacent scenes that are both too short for one clip.

    The model readily cuts a five-character line into its own scene, which
    leaves a three-second clip with nothing to show; neighbouring short scenes
    are therefore joined into one (a couplet, typically). Longer scenes are
    left untouched when the pair would not fit one clip.
    """
    merged: list[str] = []
    for segment in segments:
        if (
            merged
            and spoken_length(merged[-1]) < MIN_SCENE_CHARS
            and spoken_length(segment) < MIN_SCENE_CHARS
            and spoken_length(merged[-1]) + spoken_length(segment) <= MAX_SCENE_CHARS
        ):
            merged[-1] += segment
        else:
            merged.append(segment)
    return merged


def _split_pieces(poem: str) -> list[str]:
    """Split a poem into recitation pieces that each fit one clip.

    Sentence ends are the natural cut; a sentence that is too long on its own
    (parallel prose) is cut at its clauses. Whitespace belongs to the piece
    before it, so the pieces concatenate back to the poem.
    """
    pieces: list[str] = []
    for chunk in re.split(r"(?<=[。！？；;!?])", poem.strip()):
        if not chunk:
            continue
        leading = re.match(r"\s*", chunk).group(0)  # type: ignore[union-attr]
        if leading and pieces:
            pieces[-1] += leading
            chunk = chunk[len(leading):]
        if not chunk:
            continue
        if spoken_length(chunk) <= MAX_SCENE_CHARS:
            pieces.append(chunk)
            continue
        buffer = ""
        for clause in re.split(r"(?<=[，、,：:])", chunk):
            if not clause:
                continue
            if buffer and spoken_length(buffer) + spoken_length(clause) > MAX_SCENE_CHARS:
                pieces.append(buffer)
                buffer = ""
            buffer += clause
        if buffer:
            pieces.append(buffer)
    return pieces


def balanced_split(poem: str, groups: int) -> list[str]:
    """Partition the poem into ``groups`` scenes of roughly equal length.

    Ideal cut positions are spread evenly over the recited characters and
    then snapped to the nearest punctuation, so every scene stays near the
    average and no scene ends up absorbing the rest of the poem.
    """
    pieces = _split_pieces(poem)
    if groups <= 0 or len(pieces) <= groups:
        return pieces
    prefix = [0]
    for piece in pieces:
        prefix.append(prefix[-1] + spoken_length(piece))
    total = prefix[-1]
    # Piece index where each scene starts; the last scene runs to the end.
    starts = [0]
    for group in range(1, groups):
        ideal = total * group / groups
        # Leave one piece for every scene that still has to start.
        limit = len(pieces) - (groups - group)
        best = min(starts[-1] + 1, limit)
        best_diff = abs(prefix[best] - ideal)
        index = best
        while index < limit:
            index += 1
            diff = abs(prefix[index] - ideal)
            if diff > best_diff:
                break  # the boundaries only move further away from here on
            best, best_diff = index, diff
        starts.append(best)
    starts.append(len(pieces))
    return [
        "".join(pieces[starts[i] : starts[i + 1]]) for i in range(groups)
    ]


def balance_segments(
    poem: str, segments: list[str], max_scenes: int
) -> list[str]:
    """Repair a cut in which a scene is longer than one clip can carry.

    The model plans a short poem well, but over a long one it tends to spend
    the scene budget on the opening and drop the rest into the last scene.
    Such a cut is replaced by a balanced partition on punctuation; a cut that
    already fits is kept as the model made it.
    """
    if not segments or max(spoken_length(s) for s in segments) <= MAX_SCENE_CHARS:
        return segments
    return balanced_split(poem, max_scenes)


def parse_segments(content: str, max_segments: int = 8) -> list[str]:
    """Parse the model's segmentation reply into ordered scene texts.

    Accepts ``{"shots": [{"text": ...}]}`` (the documented shape) as well as
    a bare list of strings; an overflow is merged into the last segment so the
    poem stays covered.
    """
    text = _strip_fences(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON from model: {exc}") from exc
    raw = data.get("shots") if isinstance(data, dict) else data
    if raw is None and isinstance(data, dict):
        raw = data.get("segments") or data.get("scenes")
    if not isinstance(raw, list) or not raw:
        raise LLMError("model returned no segments")
    segments: list[str] = []
    for item in raw:
        if isinstance(item, str):
            segment = item.strip()
        elif isinstance(item, dict):
            segment = str(item.get("text", "")).strip()
        else:
            continue
        if segment:
            segments.append(segment)
    if not segments:
        raise LLMError("model returned no usable segments")
    if max_segments > 0 and len(segments) > max_segments:
        head = segments[: max_segments - 1]
        tail = segments[max_segments - 1 :]
        segments = head + ["".join(tail)]
    return segments


async def generate_storyboard(
    poem: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_shots: int = 8,
    timeout: float = 180.0,
) -> list[Shot]:
    """Call Qwen to interpret ``poem`` and return ordered storyboard shots.

    Timeout is scaled with poem length: longer poems need more time to generate
    detailed storyboard prompts (default 180s, up to 300s for very long poems).
    """
    if not api_key:
        raise LLMError("DASHSCOPE_API_KEY not configured")
    if not poem or not poem.strip():
        raise LLMError("poem is empty")
    # Scale timeout with poem length: base 180s + 1s per 10 chars, max 300s
    poem_len = len(poem.strip())
    scaled_timeout = min(300.0, max(timeout, 180.0 + poem_len * 0.1))
    logger.info("Qwen storyboard: poem %d chars, timeout %.0fs, max_shots %d",
                poem_len, scaled_timeout, max_shots)
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"古诗词：\n{poem}, 写一个用 minimaxh3 生成这个诗意像视频的提示词"},
        ],
        "temperature": 0.9,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=scaled_timeout) as http:
            resp = await http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise LLMError(f"Qwen request timed out after {scaled_timeout:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Qwen request failed: {exc}") from exc
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected Qwen response shape: {data}") from exc
    shots = parse_shots(content, max_shots)
    validate_coverage(poem, shots)
    return shots


async def segment_poem(
    poem: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_segments: int = 8,
    timeout: float = 90.0,
) -> list[str]:
    """Read the whole poem and cut it into semantic scenes.

    The model decides where one scene ends and the next begins from the poem's
    meaning and from the length a single clip can carry; the returned texts
    concatenate back to the poem verbatim.
    """
    if not api_key:
        raise LLMError("DASHSCOPE_API_KEY not configured")
    if not poem or not poem.strip():
        raise LLMError("poem is empty")
    low, high = scene_bounds(poem, max_segments)
    spoken = spoken_length(poem)
    # The average length a scene needs to cover the whole poem within the
    # scene budget; the model readily stops halfway when it is left to guess.
    per_scene = max(1, math.ceil(spoken / high))
    # A long poem means a long reply: give the model time to echo it in full.
    timeout = min(300.0, max(timeout, 60.0 + spoken * 0.15))
    logger.info("Qwen segmentation: poem %d chars, scenes %d-%d, timeout %.0fs",
                len(poem.strip()), low, high, timeout)
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SEGMENT_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"古诗词：\n{poem.strip()}\n\n"
                f"请通读全诗后分镜：全诗朗读字数共 {spoken} 字，"
                f"切成 {low}-{high} 个分镜，平均每镜约 {per_scene} 字"
                f"（每镜不超过 {MAX_SCENE_CHARS} 字）。"
            )},
        ],
        # Segmentation only picks cut points; a low temperature keeps it steady.
        "temperature": 0.3,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=timeout) as http:
            resp = await http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise LLMError(f"Qwen request timed out after {timeout:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Qwen request failed: {exc}") from exc
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected Qwen response shape: {data}") from exc
    segments = align_segments(poem, parse_segments(content, max_segments))
    if not segments:
        raise LLMError("storyboard segments do not cover the poem exactly")
    segments = merge_short_segments(segments)
    return balance_segments(poem, segments, max_segments)


async def generate_scene_prompt(
    scene_text: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    timeout: float = 60.0,
) -> str:
    """Generate a video prompt for a single scene.

    This is more reliable for long poems than generating all prompts at once.
    """
    if not api_key:
        raise LLMError("DASHSCOPE_API_KEY not configured")
    if not scene_text or not scene_text.strip():
        raise LLMError("scene text is empty")
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SCENE_SYSTEM_PROMPT},
            {"role": "user", "content": f"诗句：{scene_text}\n\n请为这句诗生成视频提示词"},
        ],
        "temperature": 0.9,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=timeout) as http:
            resp = await http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise LLMError(f"Qwen request timed out after {timeout:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Qwen request failed: {exc}") from exc
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected Qwen response shape: {data}") from exc
    text = _strip_fences(content)
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON from model: {exc}") from exc
    prompt = result.get("prompt", "").strip() if isinstance(result, dict) else ""
    if not prompt:
        raise LLMError("model returned no prompt")
    return prompt


def parse_recitations(content: str, count: int) -> list[Recitation]:
    """Parse the model's recitation plan into one Recitation per scene.

    The plan only maps onto the scenes when the model returned exactly one
    entry per scene. An instruction that does not name the language gets it
    (Bailian recites more reliably that way), an unknown emotion is dropped.
    """
    text = _strip_fences(content)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON from model: {exc}") from exc
    raw = data.get("shots") if isinstance(data, dict) else data
    if not isinstance(raw, list) or len(raw) != count:
        got = len(raw) if isinstance(raw, list) else 0
        raise LLMError(f"recitation plan has {got} entries for {count} scenes")
    plan: list[Recitation] = []
    for item in raw:
        if not isinstance(item, dict):
            item = {}
        instruction = str(item.get("instruction", "") or "").strip()
        if instruction and "普通话" not in instruction:
            instruction = f"用普通话朗诵，{instruction}"
        emotion = str(item.get("emotion", "") or "").strip().strip("[]").lower()
        plan.append(Recitation(
            instruction=instruction[:MAX_INSTRUCTION_CHARS],
            emotion=emotion if emotion in EMOTION_TAGS else "",
        ))
    if not any(r.instruction for r in plan):
        raise LLMError("model returned no recitation instructions")
    return plan


async def generate_recitations(
    poem: str,
    scene_texts: list[str],
    *,
    durations: list[float] | None = None,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    timeout: float = 90.0,
) -> list[Recitation]:
    """Write how every scene is recited, reading the whole poem at once.

    Each scene is synthesized separately; planning them together gives every
    line its place in the poem's emotional arc instead of one generic tone.
    ``durations`` (seconds per scene) let the model pick a pace that fits the
    clip, so the recitation does not have to be sped up afterwards.
    """
    if not api_key:
        raise LLMError("DASHSCOPE_API_KEY not configured")
    if not scene_texts:
        raise LLMError("no scenes to recite")
    lines = []
    for i, scene_text in enumerate(scene_texts):
        budget = ""
        if durations and i < len(durations) and durations[i]:
            budget = f"，约 {durations[i]:.0f} 秒内读完"
        lines.append(
            f"{i + 1}. 「{scene_text}」（朗读 {spoken_length(scene_text)} 字{budget}）"
        )
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": RECITATION_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"古诗词：\n{poem.strip()}\n\n"
                f"分镜（共 {len(scene_texts)} 个）：\n" + "\n".join(lines)
                + "\n\n请为每个分镜写朗诵指令。"
            )},
        ],
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=timeout) as http:
            resp = await http.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise LLMError(f"Qwen request timed out after {timeout:.0f}s") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Qwen request failed: {exc}") from exc
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected Qwen response shape: {data}") from exc
    return parse_recitations(content, len(scene_texts))
