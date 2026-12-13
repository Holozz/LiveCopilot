# LiveCopilot 第四批离线验收

2026-12-13 验收基线为 `6cf0035`。StreamHub 适配基线为本地分支 `feature/livecopilot-integration` 的 `27785e7`。以下回放使用测试数据库和合成事件。

| 场景 | 验收结果 | 证据 |
|---|---|---|
| 数据库与问答入口 | Alembic 创建 SQLite 库，从真实 FastAPI lifespan 装配服务。最近五分钟返回 2 条合成转写的时间引用，包含授权范围内的跨查询边界句。答案使用新修订，没有使用旧文本。 | [入口回放](../../tests/live/t15/test_live_entry.py) |
| 发布一致性 | JSON 与 SSE 的正文、引用相同。授权复核期撤权或撤回时，SSE 无正文 token，终态无引用。 | [入口回放](../../tests/live/t15/test_live_entry.py) |
| 弹幕分析 | 重放去重，撤回后同文计数由 2 变为 1。活跃窗口快照未命中时最多读取 1,000 条，超过上限返回不可用。来源覆盖不足时统计标记为部分。 | [事件回放](../../tests/live/t15/test_projection_pipeline.py) · [分析测试](../../tests/live/t11/test_analysis.py) |
| 候选与组合 | 用脚本模型完成改写和分析驱动草稿。分析有足够覆盖和话题时，默认关闭情感仍可生成。当前驱覆盖不足时跳过依赖草稿。 | [入口回放](../../tests/live/t15/test_live_entry.py) · [候选测试](../../tests/live/t13/test_drafts.py) |
| 后台执行 | 文件 SQLite 双实例互斥。同场未授权来源不进入索引计算。已有 T07 回归覆盖重放与进度连续确认。 | [装配测试](../../tests/live/t14b/test_live_wiring.py) · [索引测试](../../tests/live/t07/test_consumer.py) |

最近五分钟问答通过 HTTPX ASGI 传输请求本机应用，SQLite 使用文件，StreamHub 授权使用模拟 HTTP。应用启动后单并发，三轮各预热一次再测 100 次。弥补测试限流时使用每分钟 1,000 次。P50 分别为 23.21、22.93、23.07 ms，P95 分别为 26.50、26.01、30.88 ms。每请求一个检索工具，模型调用及 Token 均为 0。单个固定问题的金标引用覆盖为 2/2，每条摘录的绑定引用均可查。本测试没有执行真实模型评分、线上网络或目标负载。

测试入口为 `python -m pytest -q tests/live/t15`。完整回归使用 `python -m pytest -q`。T02 的额外 SDK 用例使用 qdrant-client 1.20.0 环境。候选数量对照可运行 `python -m eval.live_acceptance.candidate_limits`。回放中的分数和候选是合成数据。

## 启用与验证

1. 在隔离数据库核对迁移目标，通过 Alembic 升级至 0003。启动过程只检查所需表。[迁移版本](../../alembic/versions/0003_live.py)
2. 设置 `LIVE_ENABLED` 和实际要启用的 `LIVE_QA_ENABLED`、`LIVE_ANALYSIS_ENABLED`、`LIVE_DRAFTS_ENABLED`。配置 StreamHub 的可信内部身份与范围服务。候选需要配置 LLM。无 LLM 的问答使用带时间引用的摘录。[配置样例](../../.env.example)
3. 如需真实历史索引，指定 `LIVE_QDRANT_URL`、`LIVE_INDEX_VERSION` 及与已有直播集合一致的 embedding。启动仅核验集合。换代需重建并验证可比性。
4. 如需后台拉取，显式开启 `LIVE_WORKER_ENABLED`，配置 `LIVE_WORKER_SESSIONS` 和独立同步凭据。已关播场次按 60 秒节流复核，同一进程在超时后从上次成功提交的页继续。S01 当前声明覆盖为 partial，完成一轮后从头复核迟到消息。进程重启会重扫，已有事件按逻辑键和版本去重。单页仍须在阶段时限内提交。
5. 联调优先验证真实 StreamHub 鉴权、Java 编译及两条网关路径，再测 PostgreSQL 迁移与互斥、Qdrant BM25/RRF、BGE 及线上问答和候选质量。尚无生产放行记录。真实转写接入依赖上游协议。语义聚类、情感和跨轮记忆的选型仍待定。
