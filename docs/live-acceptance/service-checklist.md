# 真实环境联调记录与复核清单

2026-12-14 · [架构和当前进度](../live-architecture/README.md) · [离线基线](README.md)

[本地联调指南](../local-live.md) · [主播控制台接入验收](#streamhub-主播控制台接入验收)

## 当前验证范围

| 验证内容 | 结果与范围 |
| --- | --- |
| 应用回归 | LiveCopilot `0307423` 对应的全量测试 426 项通过、4 项跳过，Ruff 与 mypy 通过。 |
| [真实网关和 GLM](gateway-glm.md) | StreamHub `3050714`，真实登录、网关和授权控制器，使用合成弹幕。组合任务能依据已观察到的话题生成两条草稿，保留覆盖提示。改写来源和新对话隔离通过。 |
| [动态检索](worker-poll.md) | 在独立实验中使用真实 Worker、Qdrant 与模拟上游，记录新弹幕可查时间和请求量。网关联调走 SQL 热数据，两组结果分开报告。 |

尚未在同一次运行中验证浏览器实播、实时转写、Qdrant 和真实模型全链路。以下保留各批次当时的环境、测试版本及限制。

## 已验证

| 范围 | 环境与结果 | 边界 |
| --- | --- | --- |
| 应用回归 | LiveCopilot `e8b7ff1`，pytest 378 项通过，4 项跳过的 SDK 检查在独立 qdrant-client 1.20.0 环境全部通过。Ruff 与 mypy 通过。 | 存在一条 LangGraph 依赖弃用预警。 |
| Java 服务 | StreamHub `27785e7`，JDK 21，Maven，Docker Desktop，Testcontainers 运行 MySQL 和 Redis。共 58 项通过，0 跳过。 | 本次 Docker 引擎最低 API 为 1.44。首次运行跳过 14 项，仅对测试进程设置 `JAVA_TOOL_OPTIONS=-Dapi.version=1.44` 后重新运行。 |
| SQL 投影 | 临时 PostgreSQL 17 Alpine 空库升级至 0003，五个并发相同写入只应用一次，重复、修订、删除及消费进度竞争通过。两个 worker 互斥，释放后可重新获取。降至 0002 再升级，索引确认进度仍为 3。 | 项目 Compose 使用的 PostgreSQL 16 尚未复测。 |
| 跨仓 HTTP | 隔离 Spring Cloud Gateway 加载 `CopilotRoutes`，通过 Uvicorn 调 FastAPI。Spring MVC 加载 `CopilotController` 和 `GlobalExceptionHandler`，MySQL 8.4 提供两房间数据，补拉结果写入 PostgreSQL。 | 身份 introspect 由测试替身提供，未纳入完整登录、Nginx、线上配置或生产数据。 |
| Q6 | 独立 Qdrant 1.20.0，中文 BM25、BGE 稠密检索与 Query API 服务端 RRF 均可用。 | 本地小样本仅证明路径可用。尚未衡量精排、真实流量和回答质量。 |

网关用例请求 `POST /api/v1/live/chat` 和 `POST /api/v1/live/chat/stream`。房主 1700 对房间 4200 场次 5010 的请求都引用第 480 秒的同一条弹幕，流式正文拼接与 JSON 一致。上游返回 partial，回答保留覆盖缺口。房间 4300 的房主 1800 请求该场次得到 forbidden，无正文泄漏。两条路径使用 GET 或额外尾斜杠在隔离网关返回 404。中途撤权和撤回由[模拟入口回放](../../tests/live/t15/test_live_entry.py)覆盖，真实断连待测。

### Q6 小样本记录

用 `BAAI/bge-small-zh-v1.5` 在本地预计算 512 维归一化向量。测试房间三条记录为“主播在说缓存雪崩”“今天吃午饭”“开播时麦克风有杂音”。另一房间放入第一条的副本。以“缓存”“午饭”“麦克风”轮流查询，每种方式 30 次，单并发。测试 K 为 5、6、3，服务端 RRF 的 k 为 2。耗时从调用适配器到解析响应，含本机 HTTP，不含模型推理或应用精排。

| 方式 | 三题首位命中 | 越房结果 | P50 ms | P95 ms |
| --- | --- | --- | --- | --- |
| BM25 | 3/3 | 0 | 2.71 | 3.71 |
| BGE | 3/3 | 0 | 49.94 | 50.62 |
| 混合 | 3/3 | 0 | 49.98 | 50.50 |

三题均能按字面命中，无法据此判定混合检索的提升。下一轮加入同义改写、难负例、时间边界和撤回样本，按真实模型编码、查询、精排和总耗时分段记录。

### 第二轮回归

pytest 397 项通过，默认环境跳过的 4 项 Qdrant SDK 检查在独立环境全部通过。Ruff、mypy 和 Git 差异检查通过。临时 PostgreSQL 17 验证了完整来源命中缓存、不同索引代次使用各自进度，以及撤回后的缓存失效。模型规划与问答决策使用测试替身，真实模型效果及端到端延迟待评测。

## 复核条件

使用独立测试库和临时端口。上表记录一次性隔离联调，以下为复核要点。

| 阶段 | 环境与配置 | 验收 |
|---|---|---|
| Python 回放 | 现有依赖、SQLite 和模拟上游 | `python -m pytest -q`。JSON/SSE 一致，撤权和撤回后正文不发布 |
| StreamHub | POM 目标 Java 17，已检测到 JDK 21 和 Maven。准备 StreamHub 自身需用的测试服务，配置可信鉴权、scope 和单独的补拉凭据 | `mvn -pl live-service,gateway-service -am test`。再使用测试账号与两个房间，分别核验用户、场次、精确路由和 SSE |
| PostgreSQL | 沿用项目 Compose 的 PostgreSQL 16，使用新建测试库，把 `MIGRATION_DATABASE_URL` 指向该库 | 验证 0003 升级和回退，验证并发投影和后台单实例锁 |
| 直播检索 | 独立的 Qdrant 1.20.0 或经实测兼容的更高版本，配置新集合和与查询一致的 BGE 向量维度。现有客服 Compose 镜像是 v1.12.5 | 核验中文 BM25、稠密召回、前置授权过滤和服务端 RRF。分别记录单路与混合的 Recall、排序和耗时 |
| 模型 | 先完成无模型的证据摘录，再注入已授权的模型环境和测试数据 | 核验逐项引用、忠实度、候选过滤、成本与延迟。上游真实弹幕只能支持弹幕证据，转写需要另有来源 |

Qdrant 官方文档将原生全文 BM25 计分标为自 1.20.0 可用。启动时校验独立集合的文本索引、维度和代次。旧客服向量库保留其现有版本与数据。[Qdrant 全文索引说明](https://qdrant.tech/documentation/indexing/#bm25-scoring)

开启后台摘要需同时设置 `LIVE_WORKER_ENABLED` 和 `LIVE_SUMMARIES_ENABLED`。启用摘要读取时，关播场次总结先检索场次摘要，再回查原文。缺摘要时直接查询原文。

历史候选缓存通过 `LIVE_HISTORY_CACHE_ENABLED=true` 启用。仅在来源的关播边界与完整补拉记录一致，并且当前集合代次的消费进度已追平时读写缓存。StreamHub 的补拉仍返回部分覆盖，直接查询索引。命中时重新检查原文修订和范围，结果继续走应用侧精排。缓存为进程内 60 秒 TTL，容量 128 条。

索引消费进度按 `LIVE_INDEX_VERSION` 分开记录。升级后每个集合代次从事件日志补做确认，旧的全局进度无法证明该集合完整。切换或重建集合时使用新的代次，保留旧集合直至新索引追平。回放期间依然读取 SQL 热数据补位。

应用启动及回放配置见 [离线验收报告](README.md) 和 [环境变量样例](../../.env.example)。联调阶段先复核端口和独立卷，再启用网关分流；生产切换须在真实服务验证完成后单独确认。

## Q7 真实验收顺序

1. **Redis 和会话。** 先在隔离环境配置 `REDIS_URL`，迁移应用数据库，再开启 `LIVE_ENABLED` 及需要的直播能力。选定一个房间、一个场次和一套测试账号。连续发送 6 次有有效产物的单场请求，保持 `conversation_id` 一致。在测试 Redis 使用 `SCAN` 匹配 `live:conversation:v1:*`，用 `LLEN` 和 `TTL` 确认最多保留 5 轮且 TTL 为正、至多 1800 秒。重启 LiveCopilot 后用相同会话标识追问，检查短期记忆能否继续读取。
2. **真实登录和网关。** StreamHub 开启 `STREAMHUB_COPILOT_ENABLED`，将 `STREAMHUB_COPILOT_URI` 指向网关可访问的 LiveCopilot 地址，并配置允许的测试房间。LiveCopilot 配置 `STREAMHUB_AUTH_URL`、`STREAMHUB_LIVE_URL` 和与 StreamHub 一致的 scope 凭据。启用 worker 时配置独立的同步凭据及 `LIVE_WORKER_SESSIONS`，等待测试弹幕进入应用库。房主使用真实登录的 Bearer token 通过网关先问「分析最近三分钟弹幕话题」，再以相同会话标识问「刚才提到的第一个话题是什么」，分别覆盖 JSON 和 SSE。核对追问引用的弹幕和时间范围。换另一个账号、会话或场次再发第二问，检查旧会话没有泄漏。启动本地 Uvicorn 时可通过进程环境或 `.env` 提供这些参数。使用 Compose 时需将对应变量传入 API 容器。
3. **真实模型和转写。** 有可用模型后，用生成两条候选再改写第二条验证素材继承，记录模型调用量、Token 和端到端耗时。主播发言与跨来源追问需要同场、时间对齐且获准读取的转写。仅有 StreamHub 弹幕时，可完成前两项和弹幕候选回放，跨来源真实验收待转写接入。

测试凭据和 Redis 检查均限定在隔离环境。记录应用版本、匿名化请求和引用 ID，可参考[多轮回放](README.md#短期会话与追问)。

### Q7 隔离链路验收

2026-12-13 使用 LiveCopilot `2a9a33b` 和 StreamHub 联调分支，运行真实 StreamHub 鉴权与网关。在独立 Spring 进程加载 StreamHub 的授权和补拉控制器，使用临时 MySQL 8.4、PostgreSQL 17 和 Redis 7.4。用新注册的两个测试账号和两间房的合成弹幕验证。

- 通过网关注册并登录。LiveCopilot worker 从测试场次补拉弹幕并写入 PostgreSQL。第一轮 JSON 分析得到话题，第二轮 SSE 追问引用同场两条弹幕，流式正文等于终态答案。
- 另一个房主请求原房间被拒绝。同一会话标识在另一用户和房间下、同一房主更换会话标识时均进入澄清。
- 真实入口在 Redis 写入两轮，读取 TTL 为 1800 秒。重启 LiveCopilot 后，同会话仍可通过 SSE 继续追问。
- 单次样例耗时为 JSON 约 125 ms，SSE 约 640 ms。此轮使用合成弹幕和无模型摘录。真实转写、模型效果、线上负载及真实断连需另行验证。

### StreamHub 主播控制台接入验收

2026-12-14 在同类隔离环境复验。StreamHub 网关使用真实注册和登录，直播服务使用真实会话接口、MySQL 和合成弹幕。LiveCopilot 使用 PostgreSQL 与 Redis。

- 房主可以读取最近场次，其他用户和匿名请求被拒绝。开新场次后，场次接口返回新 ID，按房间配置的 worker 同步到新场弹幕，无需重启。
- 两轮 JSON → SSE、跨用户及跨会话隔离、Redis 续期和进程重启后的会话恢复通过。单次回放 JSON 约 110 ms，SSE 约 734 ms，两个时间仅为此次样例。
- Vue 组件测试验证了连续提问复用会话标识、切场后换标识并清理旧对话。此批次未覆盖浏览器实播、真实转写和真实模型生成，后续模型实测见[网关联调](gateway-glm.md)。
