# 模块索引

[文档目录](README.md) · [分层架构](02-00-architecture.md)

| 需要回答的问题 | 模块说明 | 最小测试入口 |
|---|---|---|
| 谁可以写文件，工具执行失败后怎么办 | [工具与审批](03-01-tools.md) | [审批测试](../test/test_approval.py)、[工具测试](../test/test_tools.py) |
| 为什么日志被截断，如何保留调用配对 | [上下文预算](03-02-context.md) | [上下文测试](../test/test_context.py) |
| 为什么启动时产生请求，新会话会读到什么 | [记忆与存档](03-03-memory.md) | [记忆测试](../test/test_memory.py) |
| 模型接收哪些字段，如何替换调用方 | [模型与主循环](02-01-runtime.md) | [客户端测试](../test/test_provider.py)、[循环测试](../test/test_agent_loop.py) |

修改模块时，优先用假客户端或临时目录构造可重复输入，再通过主循环检查下一次模型请求实际收到的消息。
