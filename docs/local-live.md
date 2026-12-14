# 在 StreamHub 里试用 LiveCopilot

以下步骤适用于 Windows PowerShell、Docker Desktop 和两个项目的本地源码。StreamHub 在 Docker 中运行，LiveCopilot 用本机 Python 启动。使用一份新 SQLite 文件保存直播事件，复用 StreamHub 的 Redis。第一次体验无需接入模型或向量库。

## 1. 创建直播间

在 StreamHub 根目录运行以下命令。已有服务时先确认正在使用带主播助手面板的前端和直播服务。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d --build --wait
```

打开 [StreamHub](http://localhost:8089)，注册、登录并在 [创作者中心](http://localhost:8089/creator) 创建直播间。进入控制台，地址末尾的数字就是房间 ID。以房间 42 为例，可以通过公开房间详情查询房主 ID。

```powershell
$room = (Invoke-RestMethod http://localhost:8088/api/v1/live/rooms/42).data
$room | Select-Object id, anchorId, title
```

以下示例假设房间 ID 为 42、房主 ID 为 17。请替换为实际值。房间可以多次开播，每次开播都会产生新的场次 ID。

## 2. 配置 StreamHub

在 StreamHub 的 `.env` 中更新以下配置。生成两个不同的随机值，分别用来请求授权和同步弹幕。凭据仅写入两端本地配置，避免提交或放入前端。

```dotenv
STREAMHUB_COPILOT_ENABLED=true
STREAMHUB_COPILOT_URI=http://host.docker.internal:8000
STREAMHUB_COPILOT_ROOM_IDS=42
STREAMHUB_COPILOT_TOKEN=<授权凭据>
STREAMHUB_COPILOT_SYNC_TOKEN=<同步凭据>
```

运行 `docker compose up -d --build --wait live-service gateway-service` 使配置生效。容器内网关通过 Docker Desktop 的宿主机地址访问 Python 服务。

## 3. 启动 LiveCopilot

在 LiveCopilot 仓库根目录使用 Python 3.11 或更高版本。已有开发环境可复用。新环境可以这样创建。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

创建或编辑本仓库根目录的 `.env`。复制上一步的两项实际凭据，并核对授权房间和房主。以下配置假设使用 StreamHub 默认端口。

```dotenv
LIVE_ENABLED=true
LIVE_QA_ENABLED=true
LIVE_ANALYSIS_ENABLED=true
LIVE_WORKER_ENABLED=true
LIVE_WORKER_ROOMS=[{"room_id":"42","principal_id":"17"}]
STREAMHUB_AUTH_URL=http://127.0.0.1:8081
STREAMHUB_LIVE_URL=http://127.0.0.1:8083
STREAMHUB_COPILOT_TOKEN=<授权凭据>
STREAMHUB_COPILOT_SYNC_TOKEN=<同步凭据>
DATABASE_URL=sqlite+aiosqlite:///./data/local/live-demo.db
REDIS_URL=redis://127.0.0.1:6379/1
LOCAL_EMBEDDING_ENABLED=false
CROSS_ENCODER_ENABLED=false
UNSTRUCTURED_ENABLED=false
```

配置并启用直播索引消费者后，可选设 `LIVE_ACTIVE_POLL_SECONDS=0.25`。索引推进后缩短下一轮等待，空闲时恢复 `LIVE_POLL_SECONDS`（默认 3 秒）。仅同步弹幕但未启用索引的配置不触发加速。此选项会增加整个 Worker 的授权和同步请求，见[轮询评测](live-acceptance/worker-poll.md)。

在同一目录迁移新库并启动 API。Alembic 通过进程变量读取迁移目标，确保它与应用连接同一份文件。示例监听所有网卡以供容器访问，适用于受信任的本地开发网络。

```powershell
New-Item -ItemType Directory -Force data/local | Out-Null
$env:MIGRATION_DATABASE_URL = 'sqlite+aiosqlite:///./data/local/live-demo.db'
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.asgi:app --host 0.0.0.0 --port 8000
```

### 可选的真实模型

在仓库根目录的本地 `.env` 配置模型，重启 Python 服务后生效。保留上文的直播与授权配置。要生成候选，另设 `LIVE_DRAFTS_ENABLED=true`。配置模型会让实际问题及所需证据发送给所选服务商，可能产生费用。

| 配置项 | 智谱 GLM | DeepSeek |
| --- | --- | --- |
| LLM_PROVIDER | glm | deepseek（默认） |
| 密钥变量 | GLM_API_KEY | DEEPSEEK_API_KEY |
| 模型变量 | GLM_MODEL 设为 glm-4.5-air 或 glm-4.7 | DEEPSEEK_MODEL |

GLM 使用 `https://open.bigmodel.cn/api/paas/v4`，按结构化任务关闭深度思考。密钥只放本地或环境变量，切勿写入示例文件。到期后更新密钥并重启，或清空所选密钥并重启以回到离线模式。仅设置模型不会开启直播服务。独立验证见 [GLM 回放](live-acceptance/glm.md)。

## 4. 试一轮对话

1. 房主打开「我的直播间」的控制台并开始直播。另开浏览器窗口，以观众身份在直播间发送几条同一主题的弹幕，例如「缓存命中率怎么样」「缓存多久过期」。
2. 等待后台同步，默认每 3 秒轮询一次。回到主播控制台，点击「分析最近三分钟弹幕话题」，确认输入后发送。
3. 看到话题后，继续问「刚才提到的第一个话题是什么？」。比对引用的弹幕编号和开播后秒数。点击「新对话」再问同一句，预期助手请你补充材料。
4. 如果已开启草稿和模型，在有弹幕的场次输入「分析最近三分钟弹幕话题，根据这些话题写两条弹幕」。拿到两条候选后，在同一对话输入「把第二条改得幽默一点」。核对修改的对象，再决定是否复制。若只想验证生成，可以直接输入「写两条关于 Redis 的弹幕」。
5. 结束直播后重新开播。确认面板显示新的场次编号，发送新弹幕并重新查询。按房间跟随会切换到最新场次。需要继续补拉旧场次时，可在 `LIVE_WORKER_SESSIONS` 中指定旧场和房主。

## 常见问题

| 现象 | 核对项 |
| --- | --- |
| 控制台没有助手 | 核对登录账号与房主、白名单和两项凭据。查看浏览器网络面板中 `GET /api/v1/live/rooms/{roomId}/copilot/session` 的状态。 |
| 面板提示请求失败 | 查看网关能否访问宿主机 8000 端口。确认 `LIVE_ENABLED` 已开启，Python 服务能访问 8081 和 8083。 |
| 有场次但查不到弹幕 | 核对本场是否存在已落库的消息，以及 `LIVE_WORKER_ROOMS` 中的 ID。检查 Python 日志中的 `live_storage_unavailable`、`live_worker_unavailable` 和 `live_worker_stage_failed`。 |
| 第一问正常，下一问要求补充 | 确认 Redis 可用、会话和场次一致、上一轮有可指代的结果。多个候选需要明确序号。 |
| 只看到摘录或部分完成 | 无模型时展示可核实摘录。StreamHub 无法证明消息已收全，统计只反映已观察到的弹幕。已有明确话题时仍可据此创作。 |
| 有分析结果但没有草稿 | 确认 `LIVE_DRAFTS_ENABLED=true`、所选模型密钥有效，检查是否提取到话题。覆盖不足时，需要判断气氛或精确数量的任务仍会跳过。见[组合任务复测](live-acceptance/gateway-glm.md)。 |

停止本机 Python 服务可在对应终端按 Ctrl+C。停止本次启动的 StreamHub 服务可在其根目录执行 `docker compose stop`。
