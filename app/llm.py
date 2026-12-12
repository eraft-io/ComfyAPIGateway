"""Qwen (DashScope OpenAI-compatible) storyboard generation for poems.

Generates detailed text-to-video prompts for each scene of a poem.
Supports both whole-poem generation (for short poems) and per-scene
generation (for long poems, more reliable).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import httpx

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


def _normalize(text: str) -> str:
    """Strip all whitespace so coverage comparison ignores line breaks/spaces."""
    return re.sub(r"\s+", "", text or "")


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
    joined = _normalize("".join(s.text for s in shots))
    original = _normalize(poem)
    if joined != original:
        raise LLMError(
            f"storyboard text does not cover the poem exactly "
            f"(got {len(joined)} chars, expected {len(original)})"
        )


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
