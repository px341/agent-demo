# 快速开始

[文档目录](README.md) · [运行机制](02-01-runtime.md)

先确认你想验证哪一层。第一步只验证本地执行循环。第二步才使用外部模型，可能产生费用，并会把请求中的文本、环境摘要和工具结果发给所配置的服务。

## 1. 无密钥跑通一次工具调用

在仓库根目录使用 Python 3.12 或 3.13。把代码保存到仓库外时，需保证当前解释器能导入 `myagent`。可在根目录直接粘贴到 Python 交互环境，或将代码块交给标准输入执行。

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from myagent.agent_config import AgentParams
from myagent.agent_loop import AgentLoop
from myagent.contracts import AgentRequest, LLMResponse
from myagent.tools import ToolExecutor

class DemoModel:
    def complete(self, messages, *, tools=None, max_new_tokens=None):
        if messages[-1].role == "tool":
            assert messages[-1].tool_call_id == "demo-1"
            assert "demo text" in messages[-1].content
            return LLMResponse(text="已读到 demo text")
        return LLMResponse(text="", tool_calls=[{
            "id": "demo-1", "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"demo.txt"}'}
        }])

class ReadOnly:
    def request_batch(self, calls):
        return all(name == "read_file" for name, _ in calls)

with TemporaryDirectory() as root:
    Path(root, "demo.txt").write_text("demo text", encoding="utf-8")
    loop = AgentLoop(AgentParams(cwd=root, max_turns=2), llm=DemoModel(),
                     tools=ToolExecutor(root), approval_gate=ReadOnly())
    result = loop.run(AgentRequest(user_input="读取 demo.txt"))
    print(result.stop_reason.value, result.turns_used, result.tool_calls)
    print(result.final_answer)
    assert result.stop_reason.value == "final_answer"
    assert (result.turns_used, result.tool_calls) == (2, 1)
```

预期先输出 `final_answer 2 1`，再输出读取结果。临时目录中只有合成文本。第一轮模型请求工具，第二轮检查回传结果并收尾。将上限改为 1 会在已读文件后以 `max_turns` 结束，原示例断言会相应失败。

## 2. 配置真实终端

项目终端入口依赖 `readline`，建议 Linux 或 WSL。安装 Git 和 Python，创建单独虚拟环境。普通 CLI 无需 Docker、GPU 或 SWE-bench 依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install openai python-dotenv tiktoken
python -m myagent --help
```

在**本仓库根目录**创建 `.env.llm`，或从当前进程环境注入下面三个变量。文件中的占位密钥必须替换。切换模型服务时一并检查地址、密钥、模型名和原生工具调用能力。

```dotenv
DEEPSEEK_API_KEY=replace-with-your-key
DEEPSEEK_API_BASE=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

[provider.py](../myagent/provider.py) 通过自身文件位置读取配置，已有环境变量优先。模型名为空时回退到 `deepseek-v4-flash`。兼容客户端在进程中复用，换配置后应重新启动。不要把真实配置提交到版本库或粘贴到问题报告。

先创建只含演示文本的测试目录，启动后输入「只读取 demo.txt，说明文件内容，不执行命令或修改文件」。

```bash
WORK=$(mktemp -d)
printf '%s\n' 'hello myagent' > "$WORK/demo.txt"
python -m myagent --cwd "$WORK" --no_memory
```

检查工具名、文件和输出。模型可能自行选择工具。如果任务仅要求读文件而出现命令或写入审批，可以拒绝。输入 `/exit`、`/quit` 或发送 EOF 退出。一次任务报错后可在同一终端继续提出新问题。

## 3. 选择工作区和历史策略

| 开关 | 使用场景 | 仍需注意 |
|---|---|---|
| `--cwd DIR` | 指定工作区，建议绝对路径 | CLI 会切换进程目录。文件路径有边界检查，外部命令仍继承进程权限 |
| `--memory_dir DIR` | 为不同项目分开存档，建议使用工作区外的绝对路径 | 默认路径属于助手仓库，切换 cwd 不自动分库 |
| `--no_memory` | 临时任务，跳过归档、启动汇总及跨会话注入 | 本次对话仍有历史，原始工具溢出文件由压缩器单独管理 |
| `--no_compose` | 排查压缩影响 | CLI 仅在轮次之间保留最近约 300 条消息并清理边界，不能保证输入 token 不超窗 |
| `-h`、`--help` | 查可用参数 | `max_turns`、`review_prompt` 和推理强度通过 Python 配置，不是 CLI 参数 |

首次启用记忆时可使用 `python -m myagent --cwd "$WORK" --memory_dir "$HOME/.local/share/myagent/demo"`。正常退出后再次启动，扫描旧存档可能额外请求模型。目录中可能包含源码片段和路径。详细规则见[上下文预算](03-02-context.md)和[会话归档](03-03-memory.md)。
