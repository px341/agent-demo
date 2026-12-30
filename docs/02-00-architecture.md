# 分层架构

[文档目录](README.md) · [主循环时序与 Python 接入](02-01-runtime.md)

这是按职责划分的运行时视图，所有普通 CLI 组件在同一 Python 进程内协作。工具可以启动子进程，模型通过网络访问。测试时可以替换边界组件，单独验证编排逻辑。

| 层次 | 输入与产出 | 代码与职责 |
|---|---|---|
| 入口层 | 命令行参数、终端输入 → 请求、屏幕输出 | [__main__](../myagent/__main__.py)、[参数](../myagent/argparse.py)、[CLI](../myagent/cli.py) 处理工作目录、进程生命周期和会话历史 |
| 编排层 | AgentRequest → AgentResponse | [AgentLoop](../myagent/agent_loop.py) 决定继续、复核或终止，按工具 ID 关联结果 |
| 上下文层 | 系统提示、历史、用户输入、工具定义 → 请求消息 | [环境](../myagent/environment.py)、[预算](../myagent/context/composer.py)、[计数](../myagent/context/tokens.py) 控制模型可见内容 |
| 模型适配层 | Message 列表和工具定义 → LLMResponse | [Provider](../myagent/provider.py) 处理 SDK、模型名、完整响应和用量，主循环不依赖原始 SDK 对象 |
| 工具层 | 工具名和参数 → 观察文本或分类错误 | [审批](../myagent/approval.py)、[注册](../myagent/tools/registry.py)、[执行](../myagent/tools/executor.py)、[错误](../myagent/errors.py) 共同决定副作用 |
| 持久化层 | 会话事件 → 归档、状态及摘要 | [存档](../myagent/memory/archive.py)、[调度](../myagent/memory/manager.py)、[提炼](../myagent/memory/summarizer.py) 为后续启动生成可注入的文本 |

## 两条数据路径

**一次输入**。CLI 把用户问题和此前返回的 messages 交给循环。循环构建前缀，准备工具 schema，调用客户端。工具成功或失败都会产生观察记录。下一次请求带上这些记录，模型才能基于结果改变计划。最后 CLI 显示答案并保留主循环返回的最新消息。

**两次启动**。用户输入先写入 JSONL，任务结束后再按步骤追加模型及工具事件。旧会话关闭或满足空闲条件后，下一次启动才会尝试汇总。新进程从摘要获得背景，旧程序的执行位置、进程状态与工作区文件不由摘要恢复。

## 新需求应改哪里

| 改动目标 | 首先修改 | 回归观察 |
|---|---|---|
| 换兼容端点 | Provider 的环境变量，必要时新增 LLMClient 实现 | 工具 ID、参数 JSON、reasoning_content、prompt_tokens 的解析 |
| 新增工具 | 工具模块、注册入口和测试 | 是否被声明、权限等级、错误分类、修改范围 |
| 改历史压缩策略 | AgentParams、CLI 的构造参数、ContextComposer | 成组保留、预算回退、当前用户原文和下轮历史 |
| 改记忆策略 | MemoryManager、Summarizer 和摘要提示 | 旧状态兼容、无变动时不重复请求、失败后可重试 |
| 改实验预算 | [评测脚本](../benchmarks/swebench/run_low.py) 和批量入口 | 实验快照和配置可追溯，普通交互行为不变 |

直接集成时先查看 [contracts.py](../myagent/contracts.py) 中的 Protocol 和数据类，再从 [cli.py](../myagent/cli.py) 选择装配方式。评测代码是独立运行路径，部分脚本依赖历史版本的额外模块。
