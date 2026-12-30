# myagent 开发与使用手册

myagent 是一个终端编程助手。模型决定下一步请求哪些工具，程序负责校验、审批、执行和回传。普通 CLI 直接在本机工作。评测运行器另行创建隔离容器。

**第一次使用**可以先跑[不需要密钥的例子](01-00-getting-started.md)，查看两轮调用如何得到一个答案。要处理真实代码，再配置兼容接口并进入独立工作目录。

## 分层阅读指南

| 主题 | 阅读重点 |
|---|---|
| [01 快速开始](01-00-getting-started.md) | 用临时目录完成一次离线调用，再配置终端环境 |
| [02 分层架构](02-00-architecture.md) | 从入口、编排、上下文、模型、工具到持久化，沿着[主循环](02-01-runtime.md)读代码 |
| [03 模块索引](03-00-modules.md) | [工具审批](03-01-tools.md)、[上下文预算](03-02-context.md)和[跨会话记忆](03-03-memory.md)的独立规则与测试入口 |
| [04 验证与维护](04-00-operations.md) | 区分离线回归、历史归档检查和容器评测 |

## 按任务查找源码

| 任务 | 对应文档 | 核心入口 |
|---|---|---|
| 配环境、执行只读任务、控制数据范围 | [快速开始](01-00-getting-started.md) | [cli.py](../myagent/cli.py) |
| 在 Python 中集成，理解每一轮与退出状态 | [运行机制](02-01-runtime.md) | [agent_loop.py](../myagent/agent_loop.py) |
| 查工具参数、审批策略，新增一个工具 | [工具开发](03-01-tools.md) | [registry.py](../myagent/tools/registry.py) |
| 解释长日志裁剪、历史压缩和重算 | [上下文预算](03-02-context.md) | [composer.py](../myagent/context/composer.py) |
| 核算历史结果、重放实验、区分不同基准 | [评测指南](04-02-evaluation.md) | [benchmarks](../benchmarks/README.md) |
| 选择测试、定位失败、提交改动 | [验证与排障](04-01-testing.md) | [测试目录](../test/) |

## 一次任务经过哪些组件

```mermaid
flowchart LR
  UI["CLI 或 Python 调用方"] --> Loop["AgentLoop"]
  Mem["最近 3 份会话摘要和更早会话汇总"] --> Loop
  Loop --> C["ContextComposer"]
  C --> P["兼容模型客户端"]
  P -->|最终文本| UI
  P -->|工具请求| Gate["批量审批"]
  Gate -->|同意| T["ToolExecutor"]
  T -->|结果或错误与调用 ID| Loop
  Gate -->|拒绝| End["tool_error"]
  Loop -->|任务结束后由 CLI 归档| Archive["脱敏 JSONL"]
  Archive -->|启动时提取并增量合并| Mem
```

图中展示默认 CLI 的主要路径。模型回复由主循环接收，启用复核时首份文本可能只是草稿。直接使用 Python 时可自行选择记忆、审批和压缩组件。

**版本范围**为 main 的 `3367b19`。10 月的 SWE-bench 运行器与报告位于单独的 Git 历史，当前主分支只包含 12 月五题复测的脚本与部分产物。下文命令默认在仓库根目录运行，Shell 示例使用 Bash。另见[项目首页](../README.md)。
