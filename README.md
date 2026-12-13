# LiveCopilot

LiveCopilot 是 [StreamHub](https://github.com/Holozz/StreamHub) 主播控制台里的直播助手。主播可以在开播时查看观众正在讨论的话题，追问某个观点来自哪条弹幕，再把选中的内容改写成互动草稿。

[本地联调](docs/local-live.md) · [架构与代码](docs/live-architecture/README.md) · [接口约定](docs/live-contracts/README.md) · [验证记录](docs/live-acceptance/service-checklist.md)

## 在直播间里使用

| 主播操作 | 系统如何处理 |
| --- | --- |
| 「分析最近三分钟弹幕话题」 | 按本场获准时间窗口统计消息量，提取话题。覆盖不完整时会标记部分完成。 |
| 「刚才提到的第一个话题是什么？」 | 定位上一轮的话题，重新查直播证据，给出可核对的弹幕编号和相对开播时间。 |
| 「写两条邀请观众分享观点的互动弹幕」 | 配置模型后生成候选，主播可以复制或继续要求「把第二条改得幽默一点」。发送由主播决定。 |

当前 StreamHub 提供弹幕数据。涉及主播原话的问答需要额外接入同场转写。没有配置模型时，可使用弹幕统计和带引用的原文摘录。

## 系统如何工作

```mermaid
flowchart LR
    UI[StreamHub 主播控制台] --> GW[网关]
    GW --> API[FastAPI]
    API --> Scope[校验身份和场次权限]
    Scope --> Graph[LangGraph 任务编排]
    Graph --> QA[直播问答]
    Graph --> Stats[弹幕分析]
    QA --> Draft[候选生成]
    Stats --> Draft
    Hub[StreamHub 弹幕接口] --> Worker[后台同步]
    Worker --> SQL[(直播事件与统计)]
    SQL --> QA
    SQL --> Stats
    Redis[(Redis 短期记忆)] <--> API
```

- **场次与权限**　StreamHub 管理登录、房间和开播记录。助手按当前房主授权读取数据，返回前再次检查权限、引用修订和分析版本。
- **查询与追问**　原文与统计保存在 SQL 中。需要历史混合检索时可启用独立 Qdrant 集合。单场会话保留最近 5 轮、30 分钟内的有效交互。会话历史帮助理解指代，直播事实从当前证据中核验。
- **组合任务**　任务间通过结构化结果传递话题、时间窗口和观点。缺少必需材料时跳过依赖任务。JSON 和 SSE 共用执行路径，流式正文在核验完成后分段发送。

## 运行和验证

要在浏览器操作，先按[双项目联调指南](docs/local-live.md)启动 StreamHub 和本服务。直播能力默认关闭，网页入口在 StreamHub 的「创作者中心 → 我的直播间」。

只想验证问答和上下文逻辑时，在仓库根目录使用 Python 3.11 或更高版本运行以下命令。入口回放使用临时 SQLite、模拟上游与脚本模型。

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q tests/live/t15 tests/live/test_memory.py
```

隔离联调已验证真实网关登录、弹幕同步、跨用户隔离、Redis 会话恢复和换场。测试使用合成弹幕，浏览器实播、真实转写和生成质量仍待验证。[验证条件与结果](docs/live-acceptance/service-checklist.md)

## 文档与来源

[文档索引](docs/README.md) 汇总使用说明、架构决策、评测和历史资料。项目从 [Adaptive-RAG](https://github.com/JEen-wang/Adaptive-rag) 演进而来，原客服工作台和相关教程收录在[历史资料](docs/legacy/README.md)。许可证与原作者声明见 [MIT License](LICENSE)。
