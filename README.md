# myagent

myagent 是一个在终端里协助读代码、修改文件和运行测试的 Python Agent。它通过 OpenAI 兼容接口接收模型返回的原生工具调用，在本地执行获准的操作，再把结果发回模型。可交互使用，也可把模型、工具、审批和上下文管理器分别注入 `AgentLoop`。

[快速开始](#快速开始) · [命令行选项](#命令行选项) · [在 Python 中使用](#在-python-中使用) · [测试](#测试) · [评测与结果](#评测与结果)

## 快速开始

以下命令在仓库根目录执行。项目在 Linux 和 Python 3.13 下验证，终端入口使用 `readline`。Git 工具需要本机安装 Git。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install openai python-dotenv tiktoken
python -m myagent --help
```

在仓库根目录创建 `.env.llm`，将下面的占位值换成自己的配置。该文件已加入 [.gitignore](.gitignore)。普通终端会优先读取已有环境变量。使用其他兼容服务时沿用这三个变量名，填入该服务的地址、密钥和支持工具调用的模型名。

```dotenv
DEEPSEEK_API_KEY=replace-with-your-key
DEEPSEEK_API_BASE=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

首次试用可关掉跨会话记忆，先让模型做一次只读操作。

```bash
python -m myagent --cwd "$PWD" --no_memory
```

输入「读取 myagent/argparse.py，列出命令行参数，不修改文件」。输入 `/exit` 或 `/quit` 退出。实际对话会请求所配置的模型接口，可能产生费用。

## 命令行选项

| 选项 | 行为 |
|---|---|
| `--cwd DIR` | 在指定目录内启动，默认当前目录。切换到其他项目时建议传绝对路径。 |
| `--memory_dir DIR` | 指定会话存档和摘要目录，默认是 myagent 仓库下的 `memories/`。不同项目可指定不同目录。 |
| `--no_memory` | 关闭会话存档、启动时的历史汇总和跨会话记忆注入。当前会话仍有多轮历史。 |
| `--no_compose` | 关闭上下文摘要与预算裁剪。交互会话改用 300 条历史消息的上限，并保护工具调用与返回结果的配对。 |
| `-h`、`--help` | 打印参数后退出，无需模型密钥。 |

### 工具权限和数据范围

命令行使用 [ConsoleApprovalGate](myagent/approval.py)。同一轮有多个调用时按批询问，只有整批都是只读工具才自动放行。输入 `y` 或 `yes` 批准，输入 `n` 或 `no` 拒绝。拒绝后本批不执行，当前任务以 `tool_error` 结束。

| 默认行为 | 工具 |
|---|---|
| 直接读取 | `read_file`、`list_files`、`git_status`、`git_diff` |
| 确认后写入 | `create_file`、`write_file`、`edit_file`、`create_dir`、`write_dir`、`rename_dir`、`git_apply_patch` |
| 确认后删除 | `delete_file`、`delete_dir` |
| 确认后执行命令 | `run_shell`，默认超时 30 秒。普通终端按参数列表执行单条命令，不支持直接使用管道和重定向。 |

`--cwd` 设置进程工作目录。文件和目录工具会检查解析后的路径，获准的外部命令仍使用本机账号的权限。请在可信工作区使用，审批前检查命令和参数。模型可能收到用户输入、初始文件树、工具输出及启用的记忆内容。将密钥放在模型无需访问的位置。关闭记忆不会阻止当前请求发送工具结果。

## 在 Python 中使用

下面的例子显式选择 `low`，并要求在首次准备交付时检查遗漏。模型接口需要支持 `reasoning_effort`。例子会实际调用接口，沿用终端的工具审批策略。

```python
from myagent.agent_config import AgentParams
from myagent.agent_loop import AgentLoop
from myagent.approval import ConsoleApprovalGate
from myagent.contracts import AgentRequest
from myagent.provider import OpenAICompatibleModelClient
from myagent.tools import ToolExecutor

params = AgentParams(cwd=".", max_turns=8, reasoning_effort="low")
loop = AgentLoop(
    params,
    llm=OpenAICompatibleModelClient(params),
    tools=ToolExecutor(params.cwd),
    approval_gate=ConsoleApprovalGate(),
)
response = loop.run(AgentRequest(
    user_input="阅读 myagent/argparse.py，概括启动选项。",
    review_prompt="复核是否遗漏了默认值和禁用开关。",
))
print(response.stop_reason.value, response.turns_used, response.tool_calls)
print(response.final_answer or response.error)
```

- 普通会话的 `reasoning_effort` 默认为 `None`，客户端省略该参数。同一客户端发出的主循环和摘要请求使用相同配置。
- `review_prompt` 按请求设置，默认关闭。首次收到无工具调用的回复且还有剩余轮次时，主循环保留草稿、追加一次复核请求。模型仍可调用工具，复核和修复共用原有轮数上限。若首份答案已用完轮次，直接返回该答案。
- 接续对话时，把 `response.messages` 作为下一次 `AgentRequest` 的 `messages`。上例只注入了工具和审批，若需要终端的记忆和压缩行为，可参照 [CLI 的装配方式](myagent/cli.py)。
- 直接构造 `AgentLoop` 时，调用方负责提供审批对象。传入可写工具而省略 `approval_gate` 会跳过交互确认。

### 主循环与上下文

1. [AgentLoop](myagent/agent_loop.py) 首次请求时拼接系统提示、跨会话记忆和环境快照，后续请求复用该前缀。文件树、Git 分支和日期反映初始状态，需要最新值时通过工具查询。
2. [模型客户端](myagent/provider.py) 发送消息与工具定义，解析原生 `tool_calls`，并保留接口返回的 `reasoning_content` 供后续请求回传。
3. 同一批调用获准后按顺序执行。每条工具结果与原调用 ID 配对。可恢复错误会反馈给模型，致命错误会标记已执行和跳过的调用。
4. [响应](myagent/contracts.py) 的 `stop_reason` 区分 `final_answer`、`max_turns`、`tool_error` 和 `error`。普通会话默认最多 15 轮。轮数、实际分发到执行器的工具次数和一次基准评测的尝试次数分别统计。

默认启用的 [ContextComposer](myagent/context/composer.py) 在预留输出空间后管理输入预算。工具返回的内容默认不再按固定单条 token 上限提前裁剪，工具本身仍可设置输出限制。整体达到 75% 水位时尝试汇总旧历史并降到 30%，保留当前用户原文。最新工具组单独超出窗口时按剩余空间处理，避免孤立的工具消息。可通过 `max_tool_tokens` 或 `tool_token_limits` 显式设置上限。分词优先使用 tiktoken 的 `cl100k_base`，不可用时退回近似计数。

### 本地数据

| 位置 | 内容和生命周期 |
|---|---|
| `.env.llm` | 接口凭据和模型配置。仅在本地维护。 |
| `memories/session_*.jsonl` | 启用记忆时按会话写入的脱敏消息。启动时可能调用模型汇总历史会话。 |
| `memories/.state/`、`memories/*.summary.md`、`memories/summary.md` | 直接注入最近 3 份单会话摘要，移出窗口的摘要增量并入长期汇总。记忆正文默认共用 4,000 个字符。 |
| `.storage/tool_outputs/` | 工作目录下可能保存的被裁剪工具原文。该目录与记忆开关相互独立。 |

## 测试

```bash
python -m unittest discover -s test
python -m unittest test.test_agent_loop test.test_provider test.test_swebench_low
```

单元测试通过模拟客户端运行，无需 `.env.llm` 或 API 密钥。部分用例在临时目录执行 Git 和 Shell 命令。首次使用 tiktoken 可能需要下载分词表，离线环境可设置 `TIKTOKEN_CACHE_DIR` 指向已有缓存。真实接口测试 [smoke_real.py](test/smoke_real.py) 不在上述自动发现范围内。

## 评测与结果

| 入口 | 范围 |
|---|---|
| [SWE-bench Verified Mini 五题报告](benchmarks/swebench/REPORT.md) | 12 月五道未通过题在 `kimi-k3.2-flash-eco`、`low` 下共尝试 15 次，逐题修复后 5/5 通过。首轮 0/5。 |
| [补丁核验与复跑说明](benchmarks/swebench/README.md) | 核对每题的补丁、提交版本和评分记录，了解预算、容器依赖与已有运行的恢复方式。 |
| [本地模型和检索评测](benchmarks/README.md) | Qwen3-8B、本地 C-Eval、RGB 和 MultiHop-RAG 的环境与结果。 |

SWE-bench 的生成工具在独立 Docker 容器内运行。专用的低推理强度、复核提示和逐题预算只在该批次入口启用，不会改变普通 REPL 的审批策略。
