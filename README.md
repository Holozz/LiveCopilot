# LiveCopilot

LiveCopilot 是 [StreamHub](https://github.com/Holozz/StreamHub) 主播控制台里的直播助手。主播可以在开播时了解观众正在讨论什么，沿着话题查到具体弹幕，再生成几条互动文案，由自己选择、修改和发送。

[快速开始](#快速开始) · [系统架构](docs/live-architecture/README.md) · [API](docs/live-contracts/README.md) · [评测结果](#评测结果) · [文档索引](docs/README.md)

## 直播间里的一次对话

| 主播输入 | 助手如何处理 |
| --- | --- |
| 分析最近三分钟弹幕话题，根据这些话题写两条弹幕 | 在本场获准的时间段内统计弹幕、提取话题，把话题交给草稿任务。 |
| 把第二条改得幽默一点 | 从当前对话取出第二条候选作为改写素材，返回一条新草稿。 |
| 弹幕里何时提到 Redis？ | 重新检索本场弹幕，返回可核对的事件编号和相对开播时间。 |

**数据不完整时，主播会看到什么？** 在一次网关联调中，后台同步到两条提及 Redis 的弹幕。助手提示「覆盖不完整，仅观察到弹幕 2 条」，再根据 Redis 话题生成两条候选。这里只能确认已经看到的内容，无法据此判断全场总量或观众情绪。[查看这次请求的输入和输出](docs/live-acceptance/gateway-glm.md)

## 快速开始

### 在主播控制台试用

按[双项目联调指南](docs/local-live.md)启动 StreamHub 和 LiveCopilot，登录房主账号，进入「创作者中心 → 我的直播间」。直播功能默认关闭，需要在两端启用并授权房间。

| 想体验的功能 | 需要的配置 |
| --- | --- |
| 弹幕统计、原文摘录与引用 | 开启直播入口、后台同步及对应任务，使用 SQLite 或 PostgreSQL 存储事件 |
| 连续追问、按序号改写 | 连接 Redis，保持同一用户、房间、场次和对话编号。改写还需开启草稿生成 |
| 生成互动草稿 | 选择 GLM 或 DeepSeek，配置对应密钥并开启 `LIVE_DRAFTS_ENABLED` |
| 历史混合检索 | 可选配置独立的直播 Qdrant 集合、索引版本和嵌入模型，见[索引配置](docs/live-acceptance/service-checklist.md) |

### 只在本地跑一次回放

在仓库根目录使用 Python 3.11+ 的虚拟环境执行。入口测试使用临时 SQLite、模拟上游和脚本模型，无需启动 StreamHub 或提供模型密钥。

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q tests/live/t15 tests/live/test_memory.py
```

## 系统架构

```mermaid
flowchart TD
    UI[StreamHub 主播控制台] --> GW[Spring Cloud Gateway]
    GW --> API[FastAPI · JSON / SSE]
    API --> Scope[校验身份和场次授权]
    Scope --> Graph[LangGraph 任务编排]
    Memory[(Redis 短期记忆)] <--> API
    Graph --> QA[直播问答]
    Graph --> Stats[弹幕分析]
    Graph --> Draft[草稿生成]
    QA -->|观点| Draft
    Stats -->|窗口与话题| Draft
    Hub[StreamHub 弹幕接口] --> Worker[后台同步]
    Worker --> SQL[(事件、修订与统计)]
    SQL --> Stats
    SQL --> QA
    SQL -->|增量更新| Index[(Qdrant 可选)]
    Index --> QA
    QA --> Check[复核权限与证据后返回]
    Stats --> Check
    Draft --> Check
```

- **弹幕持续到达。** [后台任务](app/live/runtime/worker.py)按授权补拉弹幕，记录修订、撤回和消费进度。[直播索引](app/live/index/qdrant.py)在 Qdrant 中统一维护 BM25 和稠密向量，两路检索先限定房间、场次和时间，再用 RRF 合并排序。
- **一个请求有多个动作。** [任务编排](app/live/orchestration/__init__.py)先用规则生成计划，模型可以补充遗漏的动作或依赖。独立任务可并行，草稿只接收所需的结构化材料，必需材料缺失时跳过。
- **追问需要记住前文。** [会话记忆](app/live/context/redis_memory.py)在单场对话中保留最近 5 轮，过期时间为 30 分钟。历史帮助定位话题和候选，涉及直播事实时仍会回查原文。[请求服务](app/live/runtime/service.py)在返回前复核权限和证据。

## 评测结果

首期评测共 12 轮。输入采用带时间、版本和预期引用的合成事件，分别验证索引维护、查询时效、对话行为和跨服务协作。

| 问题 | 实测观察 | 适用条件 |
| --- | --- | --- |
| [新增弹幕需要重建索引吗？](docs/live-acceptance/dynamic.md) | 10 万条存量下，Python BM25 全量重建 4.33 秒，Qdrant 增量写入 100 条 0.78 秒 | 向量预编码，旧侧只计 BM25。两项操作的耗时不能换算成系统加速倍数 |
| [弹幕多久能被搜到？](docs/live-acceptance/worker-poll.md) | 首轮已有消息时，开启活跃轮询后可查 P95 从 3.31 秒降至 0.47 秒 | 模拟上游、真实 Worker 和 Qdrant，每组 18 条。8 秒内同步请求从 3 次增至 16 次 |
| [记忆能帮助追问吗？](docs/live-acceptance/glm-evaluation.md) | 9 个追问从 0 个通过到 6 个，整组 24 个请求的模型调用从 6 次增加到 21 次 | GLM 单次回放。开启记忆后，更多请求从澄清进入生成 |
| [能在真实网关完成组合任务吗？](docs/live-acceptance/gateway-glm.md) | 识别话题并生成两条候选，用时 1.69 秒，保留覆盖提示 | 真实登录、网关、数据库和 GLM，合成弹幕，未启用 Qdrant。单次耗时 |

**已知限制。** 规划器在 8 个新增问法中通过 5 个，其余 3 个多安排了动作。相同内容重复出现时，回答有时漏引部分事件。StreamHub 当前只提供弹幕，核实主播原话还需要同场转写。浏览器实播、独立用户盲评和生产负载尚待验证。

[十二轮评测汇总](docs/live-acceptance/evaluation-review.md) · [实验脚本与逐题记录](docs/live-acceptance/README.md) · [服务验证清单](docs/live-acceptance/service-checklist.md)

## 文档与来源

[文档索引](docs/README.md) 汇总使用说明、架构决策、评测和历史资料。项目从 [Adaptive-RAG](https://github.com/JEen-wang/Adaptive-rag) 演进而来，原客服工作台和相关教程收录在[历史资料](docs/legacy/README.md)。许可证与原作者声明见 [MIT License](LICENSE)。
