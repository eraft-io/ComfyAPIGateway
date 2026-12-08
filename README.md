# ComfyAPIGateway

> 面向 ComfyUI MiniMax H3 视频工作流的轻量 HTTP API 网关（文生视频 T2V + 图生视频 I2V）。
> A lightweight HTTP API gateway for ComfyUI MiniMax H3 video workflows (text-to-video + image-to-video).

把前端 UI 格式的工作流（含 subgraphs）自动编译为 ComfyUI `/api/prompt` 所需的 API 格式，并将 `prompt / duration / seed / 分辨率 / turbo / 参考图` 等参数暴露为简单的 REST 接口。提交任务后，网关负责轮询进度、下载产物、回调 webhook。

It compiles the UI-format workflow (including subgraphs) into the API format required by ComfyUI `/api/prompt`, and exposes knobs such as `prompt / duration / seed / resolution / turbo / reference image` as simple REST endpoints. After submission, the gateway tracks progress, downloads artifacts, and fires webhooks.

---

## 功能特性 / Features

- **UI → API 自动编译 / Auto compilation**：展开 subgraphs（`"140:131"` 扁平节点 id），映射 widget 值，剪枝未连线节点。
  Flattens subgraphs, maps widget values onto inputs, and prunes dangling nodes.
- **多工作流 / Multiple workflows**：内置 `t2v`（文生视频）与 `i2v`（图生视频），按名选择。
  Built-in `t2v` (text-to-video) and `i2v` (image-to-video), selected by name.
- **参考图输入 / Reference image**：i2v 支持 multipart 文件上传、`image_url`、`image_base64` 或已上传文件名，自动上传至 ComfyUI 并绑定 `LoadImage`。
  i2v accepts a multipart file, `image_url`, `image_base64`, or an existing filename; the gateway uploads it to ComfyUI and binds the `LoadImage` node.
- **实时工作流热加载 / Live reload**：默认从 ComfyUI userdata 拉取工作流，定时刷新，无需重启。
  Pulls the workflow from ComfyUI userdata and refreshes on a timer.
- **任务全生命周期 / Job lifecycle**：`queued → running → completed/failed/timeout`，WebSocket 实时进度 + 轮询兜底。
  WebSocket live progress with polling as the source of truth.
- **产物下载 / Artifact download**：自动从 ComfyUI 拉取 mp4 到本地并通过接口下载。
  Fetches the mp4 from ComfyUI and serves it via the API.
- **可选鉴权 / Optional auth**：`X-API-Key`，`/health` 始终公开。
- **Webhook 回调 / Webhook**：任务结束时 POST 结果。

---

## 环境要求 / Requirements

| 项 / Item | 说明 / Description |
|---|---|
| Python | **3.12**（由 uv 管理；代码含运行时 `X \| None` 类型别名，需 ≥3.10。系统自带 macOS `python3` 为 3.9.6，不可用） |
| 依赖管理 / Deps | **uv**（`pyproject.toml` + `.python-version` + `uv.lock`） |
| 上游 / Upstream | ComfyUI `http://192.168.0.106:8188`（v0.47.0，RTX 5070 Ti 16GB，`--lowvram --listen 0.0.0.0`） |
| 工作流 / Workflow | `t2v`: `video_minimax_h3_t2v_me.json`（23 节点 / 12 输入）；`i2v`: `video_minimax_h3_i2v_image_to_vedio.json`（24 节点 / 13 输入，含 `image`） |

---

## 快速开始 / Quick Start

```bash
# 1. 安装依赖 / Install dependencies
uv sync

# 2. 配置环境变量（可选）/ Configure env (optional)
cp .env.example .env        # 按需修改 COMFYUI_URL / API_KEYS 等

# 3. 启动网关 / Start the gateway (默认 0.0.0.0:8000)
GATEWAY_PORT=8000 uv run python -m app.main
```

启动成功日志 / Successful startup log:

```
INFO:app.provider:compiled workflow e3f2b845-... (userdata:workflows/video_minimax_h3_t2v_me.json): 23 nodes, 12 inputs
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

交互文档 / Interactive docs: `http://127.0.0.1:8000/docs`

---

## 配置项 / Configuration

通过环境变量或 `.env` 配置（已有环境变量优先）。Configured via env vars or `.env` (existing env vars win).

| 变量 / Variable | 默认 / Default | 说明 / Description |
|---|---|---|
| `COMFYUI_URL` | `http://192.168.0.106:8188` | 上游 ComfyUI 地址 |
| `WORKFLOW_SOURCE` | `userdata` | `userdata`（远程）或 `file`（本地） |
| `WORKFLOW_FILE` | `video_minimax_h3_t2v_me.json` | t2v 工作流文件名 |
| `WORKFLOW_I2V_FILE` | `video_minimax_h3_i2v_image_to_vedio.json` | i2v 工作流文件名 |
| `WORKFLOW_REFRESH_SECONDS` | `600` | 工作流热刷新间隔 |
| `API_KEYS` | _(空 / empty)_ | 逗号分隔的 API Key；空则不鉴权 |
| `GATEWAY_HOST` / `GATEWAY_PORT` | `0.0.0.0` / `8000` | 监听地址 |
| `POLL_INTERVAL_SECONDS` | `2` | 轮询间隔 |
| `JOB_TIMEOUT_SECONDS` | `3600` | 任务超时 |
| `QUEUE_MISS_LIMIT` | `10` | 连续多少次不在队列/历史则判失败 |
| `ALLOW_INTERRUPT_ON_TIMEOUT` | `false` | 超时是否中断上游 |
| `WEBHOOK_TIMEOUT_SECONDS` | `10` | webhook 超时 |
| `DATA_DIR` | `./data` | SQLite 与产物存储目录 |
| `CORS_ORIGINS` | `*` | 允许的跨域来源 |
| `LOG_LEVEL` | `INFO` | 日志级别 |

---

## REST 接口 / API Reference

| 方法 / Method | 路径 / Path | 鉴权 / Auth | 说明 / Description |
|---|---|---|---|
| GET | `/health` | 公开 / Public | 健康检查（含 `comfyui` 连通性、`workflow_error`） |
| GET | `/v1/workflows` | 需要 / Required | 列出可用工作流名（`["i2v","t2v"]`） |
| GET | `/v1/workflow?name=t2v` | 需要 / Required | 工作流描述：`node_count`、`inputs`、`options.aspect_ratio`（`name` 可选 `i2v`） |
| POST | `/v1/workflow/refresh?name=t2v` | 需要 / Required | 强制重新编译指定工作流 |
| POST | `/v1/videos` | 需要 / Required | 提交生成任务（JSON，`workflow` 选 `t2v`/`i2v`），返回 `202` + 任务对象 |
| POST | `/v1/images-to-video` | 需要 / Required | **i2v 专用**：multipart 上传参考图 + 提示词，返回 `202` |
| GET | `/v1/jobs` | 需要 / Required | 任务列表（`limit`、`status` 过滤） |
| GET | `/v1/jobs/{id}` | 需要 / Required | 任务详情与进度（含 `workflow` 字段） |
| POST | `/v1/jobs/{id}/cancel` | 需要 / Required | 取消任务（中断上游） |
| GET | `/v1/jobs/{id}/outputs/{filename}` | 需要 / Required | 下载产物 mp4 |

> 鉴权 / Auth：配置了 `API_KEYS` 时，除 `/health` 外均需请求头 `X-API-Key: <key>`。
> When `API_KEYS` is set, all endpoints except `/health` require the `X-API-Key` header.

### 可调输入 / Exposed inputs

`prompt`, `duration`, `seed`, `width`, `height`, `aspect_ratio`, `megapixels`, `turbo_mode`, `turbo_steps`, `base_steps`, `fps`, `filename_prefix`

i2v 额外 / i2v extras：`workflow="i2v"`、`image`（已上传文件名）、`image_url`、`image_base64`；multipart 端点用 `image` 文件字段。
For i2v: set `workflow="i2v"` plus `image` (existing filename), `image_url`, or `image_base64`; the multipart endpoint takes an `image` file field.

宽高比选项 / Aspect ratios：`1:1`, `2:3`, `3:2`, `3:4`, `4:3`, `9:16`, `16:9`, `21:9`

---

## 端到端验证 / End-to-End Verified

以下命令均已实测跑通。All commands below have been verified end-to-end.

### 1. 提交任务 / Submit a job

```bash
curl -s -X POST http://127.0.0.1:8000/v1/videos \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "一只橘猫在阳光下的草地上奔跑，电影感镜头",
    "duration": 5,
    "seed": 7,
    "aspect_ratio": "16:9 (Widescreen)",
    "megapixels": 0.1,
    "turbo_mode": true,
    "filename_prefix": "video/lowvram_test"
  }'
```

返回 / Response (`202`)：

```json
{
  "id": "8756bbded98b4ae1980784d7d2823e42",
  "prompt_id": "...",
  "status": "queued",
  "progress": 0.0,
  "outputs": []
}
```

### 2. 轮询状态 / Poll status

```bash
curl -s http://127.0.0.1:8000/v1/jobs/8756bbded98b4ae1980784d7d2823e42
```

状态流转 / Status flow（实测 / observed）：

```
queued → running (progress 0.25 → 1.00) → completed
```

### 3. 下载视频 / Download the video

```bash
curl -s -o video.mp4 \
  http://127.0.0.1:8000/v1/jobs/8756bbded98b4ae1980784d7d2823e42/outputs/lowvram_test_00001_.mp4
```

实测结果 / Verified result：`HTTP 200`，`video/mp4`，`470681` 字节。

### 一键脚本 / One-shot script

```bash
JOB=$(curl -s -X POST http://127.0.0.1:8000/v1/videos -H "Content-Type: application/json" \
  -d '{"prompt":"一只橘猫在阳光下的草地上奔跑","duration":2,"seed":7,"megapixels":0.1,"turbo_mode":true}' \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")
echo "JOB=$JOB"
while :; do
  S=$(curl -s http://127.0.0.1:8000/v1/jobs/$JOB)
  ST=$(echo "$S" | python3 -c "import sys,json;print(json.load(sys.stdin)['status'])")
  echo "status=$ST"; [ "$ST" = completed ] && break
  [ "$ST" = failed -o "$ST" = timeout ] && { echo "$S"; break; }
  sleep 3
done
FN=$(curl -s http://127.0.0.1:8000/v1/jobs/$JOB | python3 -c "import sys,json;print(json.load(sys.stdin)['outputs'][0]['filename'])")
curl -s -o video.mp4 http://127.0.0.1:8000/v1/jobs/$JOB/outputs/$FN && echo "saved video.mp4"
```

### 实测产物 / Verified artifacts

| 任务 / Job | 参数 / Params | 输出 / Output |
|---|---|---|
| `3b9f10a3…` (t2v) | `megapixels=0.2, duration=5, turbo=true` | `608×352`, 5.17s, 24fps, 124 帧, 821KB |
| `8756bbde…` (t2v) | `megapixels=0.1, duration=2, turbo=true` | `416×256`, 2.33s, 24fps, 56 帧, 470KB |
| `9b55b5fb…` (i2v) | `image=yaya.jpg, megapixels=0.1, duration=2, turbo=true` | `320×320`, 2.33s, 24fps, 56 帧, 290KB |

---

## 图生视频 I2V / Image-to-Video

用一张参考图 + 提示词生成视频。三种提交方式（任选其一）。
Generate a video from a reference image plus a prompt. Three equivalent ways to submit.

### 方式 A：multipart 文件上传（推荐）/ Multipart upload (recommended)

```bash
curl -s -X POST http://127.0.0.1:8000/v1/images-to-video \
  -F "image=@/path/to/photo.jpg" \
  -F "prompt=画面动起来，柔和电影光，镜头缓慢推进" \
  -F "duration=2" \
  -F "megapixels=0.1" \
  -F "turbo_mode=true" \
  -F "filename_prefix=i2v_test"
```

网关自动把图片上传到 ComfyUI（`/api/upload/image`），并将返回文件名绑定到 `LoadImage` 节点。
The gateway uploads the image to ComfyUI and binds the returned filename to the `LoadImage` node.

### 方式 B：JSON + base64 / JSON with base64

```bash
B64=$(base64 -i /path/to/photo.jpg)
curl -s -X POST http://127.0.0.1:8000/v1/videos \
  -H "Content-Type: application/json" \
  -d "{\"workflow\":\"i2v\",\"image_base64\":\"$B64\",\"prompt\":\"画面动起来\",\"duration\":2,\"megapixels\":0.1,\"turbo_mode\":true}"
```

### 方式 C：JSON + 图片 URL / JSON with image URL

```bash
curl -s -X POST http://127.0.0.1:8000/v1/videos \
  -H "Content-Type: application/json" \
  -d '{"workflow":"i2v","image_url":"http://example.com/photo.jpg","prompt":"画面动起来","duration":2,"megapixels":0.1,"turbo_mode":true}'
```

> 若图片已在 ComfyUI input 目录，可直接传 `"image":"photo.jpg"`（跳过上传）。
> If the image already exists in ComfyUI's input dir, pass `"image":"photo.jpg"` directly (no upload).

### i2v 一键脚本 / I2V one-shot script

```bash
JOB=$(curl -s -X POST http://127.0.0.1:8000/v1/images-to-video \
  -F "image=@/path/to/photo.jpg" -F "prompt=画面动起来，镜头缓慢推进" \
  -F "duration=2" -F "megapixels=0.1" -F "turbo_mode=true" \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")
echo "JOB=$JOB"
while :; do
  S=$(curl -s http://127.0.0.1:8000/v1/jobs/$JOB)
  ST=$(echo "$S" | python3 -c "import sys,json;print(json.load(sys.stdin)['status'])")
  echo "status=$ST"; [ "$ST" = completed ] && break
  [ "$ST" = failed -o "$ST" = timeout ] && { echo "$S"; break; }
  sleep 3
done
FN=$(curl -s http://127.0.0.1:8000/v1/jobs/$JOB | python3 -c "import sys,json;print(json.load(sys.stdin)['outputs'][0]['filename'])")
curl -s -o i2v.mp4 http://127.0.0.1:8000/v1/jobs/$JOB/outputs/$FN && echo "saved i2v.mp4"
```

实测 / Verified：任务 `9b55b5fb…`，参考图 `yaya.jpg`，`320×320 / 2.33s / 24fps / 56 帧 / 290KB`，约 18.5s 完成，下载 `HTTP 200 video/mp4`。

---

## 低显存调参 / Low-VRAM Tuning

RTX 5070 Ti 仅 16GB 显存，而 MiniMax H3 文本编码器单独即 staged ~15GB，易 OOM。建议降低以下参数：
The 16GB card is tight for MiniMax H3 (the text encoder alone stages ~15GB). Lower these knobs to avoid OOM:

| 参数 / Param | 推荐 / Recommended | 作用 / Effect |
|---|---|---|
| `megapixels` | `0.1`（≈416×256） | 降低分辨率，显著减少 latent/激活与 VAE 解码峰值显存 |
| `duration` | `2`~`3` 秒 | 缩短时长，减少帧数与显存占用 |
| `turbo_mode` | `true` | 启用 8 步 turbo LoRA，采样更快 |

> 经验 / Note：`megapixels=0.2, duration=5` 可跑通但接近显存上限；`0.1 / 2s` 更稳妥。
> `0.2 / 5s` works but is near the limit; `0.1 / 2s` is safer.

---

## 测试 / Testing

```bash
uv run pytest -q
```

**30 passed** — 覆盖工作流编译（t2v 对照真实请求体 `post.json`、i2v 图片绑定）、参数绑定、SQLite 存储（含 `workflow` 列迁移）、以及使用假 ComfyUI 客户端的 API 端到端流程（含 i2v multipart / base64）。
Covers workflow compilation (t2v against the captured `post.json`, i2v image binding), bindings, the SQLite store (with `workflow` column migration), and the API end-to-end flow with a fake ComfyUI client (including i2v multipart / base64).

---

## 项目结构 / Project Structure

```
ComfyAPIGateway/
├── app/
│   ├── config.py        # 环境配置 / Settings
│   ├── workflow.py      # UI→API 编译 + 参数绑定 / Compiler & bindings
│   ├── comfyui.py       # ComfyUI 异步客户端 / Async client (HTTP + WS)
│   ├── provider.py      # 工作流加载/编译缓存 / Load & cache
│   ├── store.py         # SQLite 任务存储 / Job store
│   ├── jobs.py          # 任务执行器 / Job manager
│   ├── api.py           # FastAPI 接口 / REST API
│   └── main.py          # 启动入口 / Entrypoint
├── tests/               # 测试 + fixtures / Tests & fixtures
├── workflows/           # 工作流快照（t2v + i2v）/ Workflow snapshots
├── post.json            # 真实 API 请求体基准 / Captured request baseline
├── pyproject.toml       # uv 依赖 / Dependencies
└── .env.example         # 配置示例 / Config template
```

---

## 故障排查 / Troubleshooting

| 现象 / Symptom | 原因与处理 / Cause & Fix |
|---|---|
| `Errno 48 address already in use` | 8000 端口被占用：`lsof -ti:8000 \| xargs kill` 后重启。Port busy; kill then restart. |
| 上游 OOM / SSH `Broken pipe` | 显存不足：下调 `megapixels`、`duration`，开启 `turbo_mode`。Lower resolution/duration. |
| 任务 `failed: prompt disappeared…` | ComfyUI 重启清空了队列/历史，属外部因素。Upstream restart cleared queue/history. |
| WS 频繁重连 / WS reconnects | 上游满负荷或短暂不可达；监控自动退避重连，轮询兜底，不影响完成。Auto-reconnect; polling is authoritative. |
| ComfyUI `AttributeError … 'NoneType' … get('id')` | 已修复：网关现发送真实 workflow 作为 `extra_pnginfo`，不再传 `None`。Fixed by sending the real workflow. |
| `ModuleNotFoundError: No module named 'app'` | 用 `uv run pytest`（已配置 `pythonpath=["."]`）。Run via uv. |

---

## 常用命令 / Cheat Sheet

```bash
uv sync                              # 安装依赖 / install
uv run pytest -q                     # 测试 / test
GATEWAY_PORT=8000 uv run python -m app.main   # 启动 / run
curl -s http://127.0.0.1:8000/health         # 健康 / health
curl -s http://127.0.0.1:8000/v1/workflows   # 工作流列表 / list workflows
curl -s "http://127.0.0.1:8000/v1/workflow?name=i2v"   # i2v 描述 / describe i2v
# i2v 图生视频 / image-to-video
curl -s -X POST http://127.0.0.1:8000/v1/images-to-video \
  -F "image=@photo.jpg" -F "prompt=画面动起来" -F "duration=2" -F "megapixels=0.1" -F "turbo_mode=true"
```