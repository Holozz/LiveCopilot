# 真实环境联调清单

使用两仓的本地开发分支和独立测试库。Java、Maven、Docker CLI 目前已在本机。2026-12-13 核查时 Docker Linux 引擎未运行，本机 5432 和 6333 无监听。离线回放可以直接使用现有 Python 验证环境。

| 阶段 | 环境与配置 | 验收 |
|---|---|---|
| Python 回放 | 现有依赖、SQLite 和模拟上游 | `python -m pytest -q`。JSON/SSE 一致，撤权和撤回后正文不发布 |
| StreamHub | POM 目标 Java 17，已检测到 JDK 21 和 Maven。准备 StreamHub 自身需用的测试服务，配置可信鉴权、scope 和单独的补拉凭据 | `mvn -pl live-service,gateway-service -am test`。再使用测试账号与两个房间，分别核验用户、场次、精确路由和 SSE |
| PostgreSQL | 沿用项目 Compose 的 PostgreSQL 16，使用新建测试库，把 `MIGRATION_DATABASE_URL` 指向该库 | 验证 0003 升级和回退，验证并发投影和后台单实例锁 |
| 直播检索 | 独立的 Qdrant 1.20.0 或经实测兼容的更高版本，配置新集合和与查询一致的 BGE 向量维度。现有客服 Compose 镜像是 v1.12.5 | 核验中文 BM25、稠密召回、前置授权过滤和服务端 RRF。分别记录单路与混合的 Recall、排序和耗时 |
| 模型 | 先完成无模型的证据摘录，再注入已授权的模型环境和测试数据 | 核验逐项引用、忠实度、候选过滤、成本与延迟。上游真实弹幕只能支持弹幕证据，转写需要另有来源 |

StreamHub Maven 已通过 HTTPS Central 解析声明的依赖，使用独立缓存完成直播服务、网关与依赖模块的编译。58 项 Java 用例中 44 项通过，14 项 Testcontainers 用例因 Docker 不可用而跳过，包含 CopilotController 的 MySQL 联测。网关模块已编译，真实路由和 SSE 联调待验。

Qdrant 官方文档将原生全文 BM25 计分标为自 1.20.0 可用。启动时校验独立集合的文本索引、维度和代次。旧客服向量库保留其现有版本与数据。[Qdrant 全文索引说明](https://qdrant.tech/documentation/indexing/#bm25-scoring)

开启后台摘要需同时设置 `LIVE_WORKER_ENABLED` 和 `LIVE_SUMMARIES_ENABLED`。已闭播且获准的场次按原文构建场次、时间段和片段层，保留覆盖缺口。摘要可经当前检索端口读取。T12 的普通问答仍按原文检索。当前 SQL 投影没有可信封存及索引代次证明，历史候选缓存保持旁路。

应用启动及回放配置见 [离线验收报告](README.md) 和 [环境变量样例](../../.env.example)。联调阶段先复核端口和独立卷，再启用网关分流；生产切换须在真实服务验证完成后单独确认。
