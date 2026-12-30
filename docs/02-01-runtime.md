# 运行机制与 Python 接入

[分层架构](02-00-architecture.md) · [工具与审批](03-01-tools.md) · [上下文与记忆](03-02-context.md)

## 请求、步骤与结果

[contracts.py](../myagent/contracts.py) 定义主循环与各组件的协议。[cli.py](../myagent/cli.py) 负责参数、工作目录、交互与存档。[AgentLoop.run](../myagent/agent_loop.py) 只处理一次用户请求。

```mermaid
sequenceDiagram
    participant U as 调用方
    participant L as AgentLoop
    participant M as 模型客户端
    participant T as 审批与执行器
    U->>L: AgentRequest 输入和可选历史
    loop 主循环轮次尚未耗尽
        L->>M: 系统前缀、历史、当前消息、工具定义
        M-->>L: LLMResponse
        alt 有工具调用
            L->>T: 解析整批参数并审批
            T-->>L: 按顺序返回逐项结果
            L->>L: 追加 assistant 与对应 tool 消息
        else 首次草稿且允许复核
            L->>L: 保存草稿并追加一次复核请求
        else 无需复核
            L-->>U: final_answer
        end
    end
```

1. 首次构造系统前缀时合并提示、可选记忆和[环境快照](../myagent/environment.py)。目录树默认深度 3、上限 100 项。分支、文件树与日期反映初始状态。后续需要最新状态时调用工具。
2. 首次 `compose` 组织上下文，每轮调用模型前再 `recompress`。已配置客户端以非流式 `chat.completions.create` 请求模型，默认 temperature 为 0.2。响应保留 `tool_calls`、可选 `reasoning_content` 和 `prompt_tokens`。
3. 对所有工具请求先解析参数。参数 JSON 解码出错会退为 `{}`，再进入执行器校验。调用方不可把这种回退视为严格的参数校验。整批审批后串行执行，按 ID 追加结果。
4. `StepRecord` 记录原始输出、调用、观察和逐项状态。`step_to_messages` 将步骤转换成后续消息。正常返回的 `response.messages` 不带系统消息，已经包含这次用户输入，不能再次手动追加同一轮。
5. `turns_used` 按主循环模型请求计数。`tool_calls` 按分发到执行器且未跳过的调用计数。上下文摘要、启动记忆汇总可能另外产生模型请求。三者需分开统计。

## 退出和恢复

| stop_reason | 含义 | 建议处理 |
|---|---|---|
| `final_answer` | 无工具调用且无需继续复核 | 读 final_answer，修改任务另查实际差异与测试 |
| `max_turns` | 达到主循环上限 | 已执行的修改仍然存在。先查工作区，再决定是否带历史续问 |
| `tool_error` | 审批被拒或工具发生致命错误 | 查步骤 outcomes 中的 error、partial 与 skipped，不能假设整批回滚 |
| `error` | 主模型请求抛出异常 | 查 response.error 和服务配置，注意脱敏 |

默认上限 15 轮，`AgentRequest.max_turns` 可覆盖 `AgentParams.max_turns`，实际至少一轮。`review_prompt` 默认关闭，仅在第一次无工具调用且有剩余轮次时生效一次，复核仍可使用工具。主循环没有按相同错误连续出现五次自动熔断的逻辑。

## 接入已有程序

下面示例需要真实接口配置，会产生请求。仅传入准备交给模型的目录。示例通过显式审批门限定为指定读取工具，不引入跨会话文件。需要允许写入时可替换为 [ConsoleApprovalGate](../myagent/approval.py) 并提供交互终端。

```python
from pathlib import Path
from myagent.agent_config import AgentParams
from myagent.agent_loop import AgentLoop
from myagent.context import ContextComposer
from myagent.contracts import AgentRequest
from myagent.provider import OpenAICompatibleModelClient
from myagent.tools import ToolExecutor

class ReadGate:
    def request_batch(self, calls):
        return all(name in {"list_files", "read_file"} for name, _ in calls)

params = AgentParams(cwd=str(Path("myagent").resolve()), max_turns=8)
client = OpenAICompatibleModelClient(params)
composer = ContextComposer(max_input_tokens=params.max_input_tokens,
                           max_output_tokens=params.max_output_tokens, llm=client)
loop = AgentLoop(params, llm=client, tools=ToolExecutor(params.cwd),
                 approval_gate=ReadGate(), composer=composer)
first = loop.run(AgentRequest(user_input="只读取 argparse.py，列出启动参数。"))
if first.stop_reason.value == "final_answer":
    follow = AgentRequest(user_input="只说明与记忆有关的选项。", messages=first.messages,
                          review_prompt="核对默认行为，纠正遗漏。")
    second = loop.run(follow)
    print(second.stop_reason.value, second.final_answer or second.error)
else:
    print(first.stop_reason.value, first.error)
```

直接构造循环时，省略 `approval_gate` 将跳过交互审批。省略 `composer` 不会自动获得 CLI 预算管理。显式构造压缩器时要把希望生效的配置传给它。嵌入式调用还需自行处理存档、退出、异常和用户间隔离。不同用户和工作区不要共用同一 Loop 的前缀与消息。
