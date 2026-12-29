"""agent 的参数。

`AgentParams.system_prompt` 可写提示词文件名：赋值时会自动读取
`prompts/` 目录下对应文件（自动补 .md 后缀）的完整内容。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

BASE_DIR = Path(__file__).resolve().parent.parent
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
MEMORY_DIR = BASE_DIR / "memories"


@dataclass(frozen=False, slots=True)
class AgentParams:
    """agent 的参数。"""

    # 工作目录：myagent 运行时的当前工作目录，默认为 "."。
    cwd: str = "."

    # token 限制：用于限制消息的最大长度，默认为 128000。
    max_input_tokens: int = 128000

    max_output_tokens: int = 16392

    # 最大轮数：用于限制消息的最大轮数，默认为 15。
    max_turns: int = 15

    # 可选的单条工具输出 token 上限；默认由整体上下文预算管理。
    max_tool_tokens: int | None = None

    # 可选的按工具名覆盖配置。
    tool_token_limits: dict[str, int] = field(default_factory=dict)

    # 上下文压缩：双水位线迟滞控制（到达高水位触发 summarize+trim，压到低水位以下）。
    compact_trigger_ratio: float = 0.75
    compact_target_ratio: float = 0.30

    # 上下文压缩：触发压缩时保留最近若干语义单元（工具组或单条消息）及占比软上限。
    keep_recent_groups: int = 6
    recent_budget_ratio: float = 0.15

    # 上下文压缩：单次增量摘要输出 token 上限。
    summary_max_tokens: int = 2500

    # 上下文压缩：兼容字段；None 表示不启用提前 tool 总量硬删，统一交由 75% 双水位线管理。
    max_total_tool_tokens: int | None = None

    # 工具执行超时秒数；None / <=0 表示不超时。
    tool_timeout: float | None = None

    # 记忆存档目录：会话原文 jsonl + 摘要 + .state 水位线；空串表示不启用记忆。
    memory_dir: str = MEMORY_DIR

    # system_prompt 的路径
    prompt_dir: str = PROMPT_DIR

    # 仅在显式指定时传给兼容接口。主循环和摘要共用同一个客户端。
    reasoning_effort: str | None = None


Role = Literal[
    "system",
    "user",
    "assistant",
    "tool",
]


@dataclass(slots=True)
class Message:
    """
    Agent内部统一消息格式。
    """

    role: Role

    content: str | None = None

    # 工具调用信息
    tool_calls: list[dict[str, Any]] = field(
        default_factory=list
    )

    # 工具返回结果
    tool_call_id: str | None = None

    # 扩展字段
    metadata: dict[str, Any] = field(
        default_factory=dict
    )
