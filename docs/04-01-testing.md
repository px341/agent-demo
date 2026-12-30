# 测试与故障排查

[验证与维护](04-00-operations.md) · [快速开始](01-00-getting-started.md)

## 按改动选择测试

在仓库根目录激活开发环境。先跑变化相关的测试，再跑完整发现。部分测试依赖 Git 和本地 Shell。CLI 依赖 readline，完整发现建议使用 Linux 或 WSL。

```bash
python -B -m unittest test.test_context test.test_agent_loop test.test_approval
python -B -m unittest test.test_tools test.test_shell_git test.test_errors
python -B -m unittest test.test_memory test.test_cli test.test_environment
python -B -m unittest test.test_provider test.test_swebench_low
python -B -m unittest discover -s test
```

单元测试使用模拟客户端。首次分词可能需要下载词表，可用 `TIKTOKEN_CACHE_DIR` 指向已有缓存。[smoke_real.py](../test/smoke_real.py) 不在默认发现范围，运行前应检查真实接口、费用和发送内容。需要隔离的实验参见[评测指南](04-02-evaluation.md)。

## 从症状追到原因

| 症状 | 先找什么 | 处理 |
|---|---|---|
| 帮助命令导入失败 | readline、openai、dotenv 所在环境 | 确认解释器、虚拟环境、仓库根目录，Windows 可用 WSL |
| 接口未鉴权或模型不符 | provider 的进程变量和 .env.llm | 核对地址、模型名和变量是否存在。换配置后重启，不打印密钥 |
| 任务很快以 tool_error 结束 | 审批输入、最后一步 outcomes | 区分拒绝、工具超时和其他致命错误。检查已执行的文件变更 |
| 相同参数反复报错 | 调用名、参数、error_type 和工作区状态 | 给模型补充可用路径或约束，检查最大轮数。当前没有基于次数的相同错误熔断 |
| 工具消息配对报错 | 发给客户端的 assistant.tool_calls 和随后 tool_call_id | 用三调用样例在不同预算下检查是否完整保留或整组移出 |
| 输出中间内容丢失 | Shell 自身限制、单条上限、整体预算 | 核对 overflow_path 与原始日志。不要假设每次都有完整备份 |
| 新会话内容过时 | memory_dir、mtime、单次摘要、aggregate.json | 比对各层输入与状态，查看聚合错误和截断。重新建立 Loop 后再判断 |
| Git 差异与预期不符 | 分支、cwd、暂存区和未跟踪文件 | 分别检查 git_status、git_diff 和 cached 选项，普通 diff 不直接列出未跟踪文件内容 |

## 回归记录

为每个失败样例保存提交号、命令、Python 版本、模型标识、是否启用记忆和压缩、轮数、工具名称和脱敏错误。工作区有写操作时，额外记录改动前后差异。不要把密钥、完整会话或私有代码作为默认的调试附件。

发布前至少检查帮助命令、离线两轮示例、审批拒绝、超长结果、可恢复错误、摘要失败回退、无变更时跳过摘要。测试环境、使用的分词器和实际执行集合应与通过数一起记录。
