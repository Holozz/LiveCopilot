# LiveCopilot 直播接口与交换样例

## 从主播控制台发起追问

通过 StreamHub 网关携带房主的 Bearer Token 请求 `GET /api/v1/live/rooms/42/copilot/session`。从响应中读取 `data.sessionId`。若房间尚无场次，先开播。下面假设最近场次为 501。

```json
{
  "room_id": "42",
  "live_session_ids": ["501"],
  "source_types": ["danmaku"],
  "conversation_id": "demo-1",
  "message": "分析最近三分钟弹幕话题"
}
```

将请求发往 `POST /api/v1/live/chat`。若首轮返回了话题，保持其他字段一致，将 `message` 改为「刚才提到的第一个话题是什么？」。多轮追问需要 Redis。当前控制台使用 JSON，其他客户端也可用同一请求体调用流式接口。

JSON 响应直接包含 `status`、`answer`、`results`、`citations` 和 `trace_id`。当状态为 `partial` 时，检查各项任务的状态和告警。草稿在对应任务的 `typed_output.candidates` 中。引用的时间单位是相对开播时刻的毫秒数。

例如「分析最近三分钟弹幕话题，根据这些话题写两条弹幕」可能同时返回以下结果。客户端应按任务展示内容，并保留覆盖提示。

| 字段 | [网关实测样例](../live-acceptance/gateway-glm-after.json)中的值 | 展示建议 |
| --- | --- | --- |
| 顶层 `status` | `partial` | 部分完成，仍有可展示的结果 |
| 分析任务 | `status=partial`，`warnings` 含 `partial_coverage` | 说明只观察到 2 条弹幕，避免称为完整总量 |
| 草稿任务 | `status=ok`，有 2 个候选 | 按 `rank` 展示，用户可以继续改写第二条 |

如果任务为 `skipped` 且 `error_code=dependency_failed`，表示上游没有提供满足条件的材料。此时不要假定 `typed_output` 有值。

SSE 连接建立后先收到 `started`，随后可能出现 `node` 进度。成功或部分成功的正文经复核后以 `token` 分段发出。以 `answer` 事件的 `data` 为最终结果，`done` 标记正常结束。

## 契约测试样例

以下样例的初始基线为 LiveCopilot `2a12a62` 和 StreamHub `6e5a3df`。以下均为合成交换样例。最外层的 method、path 和场景名仅用于组织测试。各方直接收发对应的 request、query 和响应值。

| 文件 | 入口 | 约定 |
| --- | --- | --- |
| [chat.json](chat.json) | POST /api/v1/live/chat | 仅接受 LiveRequest。非法身份覆盖字段在执行前拒绝。正常响应为 LiveResult，业务越权没有场次详情。 |
| [stream.json](stream.json) | POST /api/v1/live/chat/stream | 数组中每项单独编码成一条 SSE `data: {…}\n\n`。连接前未认证返回 HTTP 401。复核后才发 token，撤权时检查 answer 中的 refused 状态，断连取消。 |
| [scope.json](scope.json) | POST /internal/copilot/v1/scope | 可信主体由服务端提供。data 为 AccessScope。逐个范围求交，显式请求 501、502 但只获准 501 时整体拒绝。 |
| [messages.json](messages.json) | GET /internal/copilot/v1/sessions/{sessionId}/messages | roomId 必须匹配场次。afterId 从 "0" 开始，按数值升序，limit 为 1–100。ok、last、empty 依次使用前页 next_after_id。 |

StreamHub 网关仅将上述两条精确 POST 转发到 LiveCopilot，受现有登录保护。严禁信任客户端主体头。内部端点要求校验调用服务身份，使用 Java ApiResponse 信封，拒绝时 data 为空。没有授权策略或可信通道时禁用真实数据。禁止传递访问令牌给模型。单场请求通过 `conversation_id` 关联最近交互。服务端结合已认证用户、房间和场次确定记忆范围。

源系统 ID 和游标为十进制字符串。UTC 时间戳采用毫秒精度。用户时区仅用于本地日期换算。房间 42 在 10:00:00Z 开场 501，10:10:00Z 结束，10:12:00Z 再开场 502。10:10:00Z 至 10:12:00Z 为左闭右开空档。消息 9001 与 9002 都落在 501 的 [300123,300124) 毫秒，重放同一 ID 只记一次。歧义和负偏移均不强行归入某场。afterId 仅是来源分页位置，整页提交后才能保存。has_more 为假仍可能有迟提交，以 coverage 的 partial 或 complete 表示可证实的完整性。投影进度另用 change_seq。

Python 公共边界从 `app.live.contracts` 导入。请求流程为 `resolve(principal_id, request, as_of, trace_id=...)` → `run(context, request, handlers, progress)` → `recheck(scope, targets)`，均为异步。resolve 也可直接返回 LiveResult。异步 handler 接收 task、context、仅映射公开前驱字段的 inputs 和共享 budget，返回 TaskResult。测试替身仅在 `tests.live.shared.fakes` 提供。入口见[路由](../../app/api/routes/live.py)和[服务执行流程](../../app/live/runtime/service.py)。
