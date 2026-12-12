# LiveCopilot 公共契约 v0.2

基线为 LiveCopilot `2a12a62` 和 StreamHub `6e5a3df`。以下均为合成交换样例。最外层的 method、path 和场景名仅用于组织测试。各方直接收发对应的 request、query 和响应值。

| 文件 | 入口 | 约定 |
| --- | --- | --- |
| [chat.json](chat.json) | POST /api/v1/live/chat | 仅接受 LiveRequest。非法身份覆盖字段在执行前拒绝。正常响应为 LiveResult，业务越权没有场次详情。 |
| [stream.json](stream.json) | POST /api/v1/live/chat/stream | 数组中每项单独编码成一条 SSE `data: {…}\n\n`。连接前未认证返回 HTTP 401。复核后才发 token，撤权按 revoked 收尾，断连取消。 |
| [scope.json](scope.json) | POST /internal/copilot/v1/scope | 可信主体由服务端提供。data 为 AccessScope。逐个范围求交，显式请求 501、502 但只获准 501 时整体拒绝。 |
| [messages.json](messages.json) | GET /internal/copilot/v1/sessions/{sessionId}/messages | roomId 必须匹配场次。afterId 从 "0" 开始，按数值升序，limit 为 1–100。ok、last、empty 依次使用前页 next_after_id。 |

外部仅匹配上述两条精确 POST，受现有登录保护。严禁信任客户端主体头。内部端点要求校验调用服务身份，使用 Java ApiResponse 信封，拒绝时 data 为空。没有授权策略或可信通道时禁用真实数据。禁止传递访问令牌给模型。conversation_id 仅作请求关联。

源系统 ID 和游标为十进制字符串。UTC 时间戳采用毫秒精度。用户时区仅用于本地日期换算。房间 42 在 10:00:00Z 开场 501，10:10:00Z 结束，10:12:00Z 再开场 502。10:10:00Z 至 10:12:00Z 为左闭右开空档。消息 9001 与 9002 都落在 501 的 [300123,300124) 毫秒，重放同一 ID 只记一次。歧义和负偏移均不强行归入某场。afterId 仅是来源分页位置，整页提交后才能保存。has_more 为假仍可能有迟提交，以 coverage 的 partial 或 complete 表示可证实的完整性。投影进度另用 change_seq。

Python 公共边界从 `app.live.contracts` 导入。请求流程为 `resolve(principal_id, request, as_of, trace_id=...)` → `run(context, request, handlers, progress)` → `recheck(scope, targets)`，均为异步。resolve 也可直接返回 LiveResult。异步 handler 接收 task、context、仅映射公开前驱字段的 inputs 和共享 budget，返回 TaskResult。测试替身仅在 `tests.live.shared.fakes` 提供。此版本不注册路由、加载模型或处理对话历史。
