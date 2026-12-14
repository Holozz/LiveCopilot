# 第十一轮 · StreamHub 网关与 GLM 联调

2026-12-14，StreamHub 3050714，LiveCopilot 8f7ff00，glm-4.5-air。直接指定话题可以生成两条弹幕并追问改写第二条。要求系统先分析弹幕，再根据分析写两条时，只拿到了分析结果。

## 怎么测

使用隔离的 MySQL 8.4、PostgreSQL 17 和 Redis 7.4。启动 StreamHub Auth、Spring Cloud Gateway、单独装配的真实 CopilotController，以及 LiveCopilot API 和后台同步。通过网关注册登录两个账号，在 MySQL 写入两个房间的合成场次和弹幕。等待 worker 从 StreamHub 补拉到 PostgreSQL，再用房主身份走网关发请求。

没有经过浏览器、推流和 WebSocket 发送端。未启用 Qdrant 和本地嵌入模型。此次验证了数据库热数据查询，不能据此评价向量检索。测试结束后停止临时服务。下列耗时是最后一次运行的客户端单次观测，包含本机网关和服务处理时间。

## 会话及权限

- 房主用 JSON 分析最近三分钟话题，125 ms，识别 Redis。SSE 追问第一个话题，2,093 ms，逐段拼接与最终回答一致。
- 预期引用 8101、8102，两条正文均为 Redis Redis。追问只引了 8101，来源合法，严格集合判定失败。重启 API 后再问引用了两条。两次结果有差异，不能归因于重启。
- 另一账号请求原房间被拒绝且没有引用。另一账号在本人房间复用同一对话编号、原账号另开对话，均要求澄清。原账号两轮记录在 Redis 中，观测 TTL 为 1,800 秒。
- 首次离线运行未加载项目 GLM 配置，未计入模型测量。首次启用 GLM 时因引用不全停止。后续保留精确匹配判定，单独检查引用归属，继续执行剩余步骤。第四次运行加入直接指定话题的对照。

## 重启后的五个请求

[逐题响应、检查结果和模型计量](gateway-glm.json) · [网关探测程序](../../eval/live_acceptance/gateway_probe.py)

| 请求 | 耗时 | 实际观察 |
|---|---:|---|
| 弹幕里何时提到 Redis | 875 ms | 返回第 560、570 秒及两条引用。标记覆盖不全和降级 |
| 分析弹幕话题并据此写两条 | 985 ms | 数量 2、话题 Redis 正确，草稿跳过 |
| 直接写两条关于 Redis 的弹幕 | 750 ms | 返回两条，第二条涉及持久化 |
| 把第二条改得幽默一点 | 578 ms | 返回一条。实际发给模型的 source 与第二条规范化后相同 |
| 新对话重复改写请求 | 94 ms | 要求提供原文，没有引用或候选 |

最后一次运行从首次问答到重启后结束，共记录 GLMProvider.generate 成功返回 9 次，合计 3,285 Token。临时计量器只记录 generate 的用量、耗时、输出上限和草稿来源，无法据此统计流式调用或之前几次尝试的总费用。网关探测程序本身只读取公开响应。关键词和数量检查不能证明草稿事实准确，例如模型自行加入了持久化相关表述。

## 为什么组合任务失败

1. StreamHub 的 live-service/src/main/java/com/streamhub/live/CopilotController.java 第 135 行对补拉页固定返回 partial。当前没有证据证明三分钟内的消息已全部同步。
2. [分析处理器](../../app/live/analysis/__init__.py)返回了话题，同时附带 partial_coverage。此时能确认收到两条消息，不能推断全场只有两条。
3. [任务模板](../../app/live/orchestration/plan.py)要求草稿使用分析的窗口和话题。[project 和 dispatch](../../app/live/orchestration/__init__.py)拒绝未明确允许的部分结果，将草稿标为 skipped / dependency_failed。该步骤没有向生成模型提交草稿请求。

建议单独评审是否允许创作类任务使用已观察到的话题，并在界面提示采样范围。精确统计和情绪结论仍应保留覆盖约束。本轮保留现有业务规则。

## 复测五个请求

准备上述隔离环境，开启直播问答、分析、草稿、Redis 记忆、GLM 和 worker。房间 4200、场次 5010 已开播十分钟，最近 40、30 秒各写入一条 Redis Redis，事件编号分别为 8101、8102。另一房间 4300、场次 5110 写入 8201，内容为 MySQL MySQL。确认同步后，在三分钟窗口内执行。将房主登录令牌通过当前进程的 STREAMHUB_PROBE_TOKEN 提供，端口按本机网关填写。

```powershell
python -m eval.live_acceptance.gateway_probe --port 8080 --out eval/reports/gateway-local.json
```

命令只执行五个请求，不负责建库、重启或计量内部调用。任一响应检查失败时退出码为 1，当前组合任务预计会触发该状态。更换样本后需要相应更新固定编号和主题。
