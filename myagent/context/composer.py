"""上下文压缩：双水位线（75% → ≤30%）Summarize+Trim 流水线。

核心设计：
- **Part 3（当前用户输入）铁律保护**：token 全额预留，原样保留不丢弃、不改写；
- **Part 1（system + memory）**：正常不触发；仅当 system 自身超预算时优先压缩
  ``## 跨会话记忆`` 段，不够再截尾部；
- **Part 2（session history）两层机制**：
  1. **可选的入列工具裁剪**：默认保留完整工具结果。调用方显式配置单条上限时，
     超限结果在入列时裁剪并打标 ``clipped=True``，避免反复改写；
     - ``ToolError`` 错误输出不裁剪；unified diff 走 ``clip_diff_hunks``；
       ``read_file`` 走按行边界 3:7 裁剪并标注省略行号；其余走 3:7 头尾裁剪；
     - 配置了 ``overflow_dir`` 时顺手把超限工具原文落盘，裁剪标记给出路径供回查。
  2. **双水位线迟滞压缩（默认 75% 触发 → 压到 ≤30% → 下次 75% 再压）**：
     - 30% ~ 75% 区间零改动直通，吃满 KV Prefix Cache；
     - 到达 75% 高水位（结合服务端 ``usage.prompt_tokens`` 或本地估算）时，
       保护 ``system`` + 当前 ``user_input`` + 最近 ``keep_recent_groups`` 个
       完整语义单元（受 ``recent_budget_ratio`` 软上限约束，不拆散工具配对组），
       将更早历史交 LLM 生成增量结构化摘要，力求整体压至 ≤30%；
     - 若受固定开销限制无法压到 30%，自动抬高防抖水位避免死循环；
     - LLM 不可用或摘要调用失败时优雅降级为配对安全 Trim 兜底，保证最终不超硬预算。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..agent_config import PROMPT_DIR, Message
from ..contracts import LLMClient
from .tokens import (
    clip_diff_hunks,
    clip_head_tail,
    clip_read_file_output,
    count_message_tokens,
    count_tokens,
    count_tools_tokens,
    truncate_to_tokens,
)

#: system prompt 中跨会话记忆段的固定标题（与 memory/manager.py 一致）。
_MEMORY_MARKER = "## 跨会话记忆"

#: 压缩后的标记文案。
_CLIPPED_MARK = "…[已裁剪]"

#: 会话内增量摘要消息的固定前缀（同时用于识别旧摘要做滚动合并）。
SUMMARY_PREFIX = "[历史上下文摘要]"

#: 默认兜底压缩提示词（当提示词文件缺失时使用）。
_FALLBACK_COMPACT_PROMPT = (
    "你是上下文压缩器。请将以下较早对话压缩为紧凑的中文 Markdown 摘要，"
    "保留：用户目标与约束、已修改文件与进度、关键发现与工具报错、待办下一步。"
    "若输入中已有 [历史上下文摘要]，请融合更新为一份最新摘要。"
)

#: 摘要输入 transcript 的字符上限（防摘要请求本身超窗）。
_MAX_COMPACT_TRANSCRIPT_CHARS = 48000

#: 文件名安全清洗正则。
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _is_error_tool_message(message: Message) -> bool:
    """错误类 tool 消息：不裁剪。

    错误文本本身短（工具层已把错误输出截断到 2000 字符内），且是模型修正
    参数/命令的关键回灌依据；裁剪反而可能切掉关键错误行号或命令。
    """
    if (message.metadata or {}).get("error_type"):
        return True
    return (message.content or "").startswith("ToolError[")


def _is_diff_content(content: str | None) -> bool:
    """unified diff 特征（git diff / git apply 的输出）。"""
    text = content or ""
    return "diff --git" in text or "@@ -" in text


def _is_summary_message(message: Message) -> bool:
    """是否为此前生成的上下文增量摘要消息。"""
    if (message.metadata or {}).get("is_context_summary"):
        return True
    return (message.content or "").startswith(SUMMARY_PREFIX)


def _strip_code_fence(text: str) -> str:
    """去掉模型可能误加的外层 markdown 代码块包裹。"""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return stripped


class ContextComposer:
    """按双水位线与单条工具预算压缩输入上下文；不修改入参消息对象。"""

    def __init__(
        self,
        max_input_tokens: int,
        max_output_tokens: int,
        max_tool_tokens: int | None = None,
        max_total_tool_tokens: int | None = None,
        *,
        tool_token_limits: dict[str, int] | None = None,
        llm: LLMClient | None = None,
        prompts_dir: Path | str | None = None,
        overflow_dir: Path | str | None = None,
        compact_trigger_ratio: float = 0.75,
        compact_target_ratio: float = 0.30,
        keep_recent_groups: int = 6,
        recent_budget_ratio: float = 0.15,
        summary_max_tokens: int = 2500,
    ):
        # 输出预留：防止输入塞满窗口导致真实端点 400（max_output_tokens 或 20% 取小）。
        reserve = min(max_output_tokens, int(0.2 * max_input_tokens))
        self.input_budget = max(1, max_input_tokens - reserve)
        self.max_tool_tokens = max(0, max_tool_tokens) if max_tool_tokens is not None else None
        self.tool_token_limits: dict[str, int] = {
            k: max(0, int(v)) for k, v in (tool_token_limits or {}).items()
        }
        # None 表示不启用旧版 tool 总量提前硬删，统一交给 75% 双水位线处理。
        self.max_total_tool_tokens = (
            max(0, max_total_tool_tokens)
            if max_total_tool_tokens is not None
            else None
        )

        self.llm = llm
        self.prompts_dir = Path(prompts_dir) if prompts_dir is not None else PROMPT_DIR
        self.overflow_dir = Path(overflow_dir) if overflow_dir is not None else None

        self.compact_trigger_ratio = min(0.95, max(0.1, float(compact_trigger_ratio)))
        self.compact_target_ratio = min(
            self.compact_trigger_ratio, max(0.05, float(compact_target_ratio))
        )
        self.keep_recent_groups = max(1, int(keep_recent_groups))
        self.recent_budget_ratio = min(0.5, max(0.05, float(recent_budget_ratio)))
        self.summary_max_tokens = max(128, int(summary_max_tokens))

        # 防抖水位：正常为 compact_trigger_ratio（0.75）；若固定开销本身过高
        # 导致压不到 30%，动态抬高下一次触发线防止每轮反复摘要。
        self._effective_trigger_ratio: float = self.compact_trigger_ratio

        # 服务端真实 prompt_tokens 缓存（配合轮内增量消息估算）。
        self._last_prompt_tokens: int | None = None
        self._last_message_count: int = 0

        # 观测统计：记录触发上下文压缩的次数与最近一次摘要文本。
        self.compaction_count: int = 0
        self.last_summary: str | None = None

    def record_usage(
        self, prompt_tokens: int | None, message_count: int
    ) -> None:
        """记录最近一次 LLM 请求的服务端真实 prompt_tokens 与消息条数。"""
        if prompt_tokens is not None and prompt_tokens > 0 and message_count > 0:
            self._last_prompt_tokens = int(prompt_tokens)
            self._last_message_count = int(message_count)

    def reset_usage(self) -> None:
        """重置服务端 usage 缓存（前缀发生重写或会话重置时调用）。"""
        self._last_prompt_tokens = None
        self._last_message_count = 0

    def compose(
        self,
        system_prompt: str,
        history: list[Message],
        user_input: str,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[Message]:
        """组装 system + history + user，按单条工具约束与双水位线压缩。

        返回值：``[system] + 处理后的 body``，其中 ``user_input`` 永不丢失、不改写。
        """
        user_tokens = count_tokens(user_input)
        tools_tokens = count_tools_tokens(tools)
        system_budget = self.input_budget - user_tokens - tools_tokens
        system_text = self._compress_system(system_prompt, system_budget)
        system_msg = Message(role="system", content=system_text)

        body = [*history, Message(role="user", content=user_input)]
        compressed = self._process_body(
            system_msg, body, user_input=user_input, tools=tools
        )
        return [system_msg, *compressed]

    def recompress(
        self,
        messages: list[Message],
        user_input: str | None = None,
        *,
        tools: list[dict[str, Any]] | None = None,
    ) -> list[Message]:
        """对已组装好的消息列表执行压缩；主循环每轮发给 LLM 前调用。

        - 第一条 system 保留不重复截断；
        - ``user_input``（未提供时为最后一条 user 消息）受铁律保护，永不丢弃；
        - 显式配置单条上限时，超限 tool 输出入列裁剪一次；
        - 30%~75% 区间零改动直通，到达 75% 水位线才触发 Summarize+Trim。
        """
        if not messages:
            return messages
        system_msg = messages[0]
        body = list(messages[1:])
        compressed = self._process_body(
            system_msg, body, user_input=user_input, tools=tools
        )
        return [system_msg, *compressed]

    # ---- Part 1：system prompt 压缩 ----

    def _compress_system(self, prompt: str, budget: int) -> str:
        if budget <= 0:
            return truncate_to_tokens(prompt, 1) if prompt else ""
        if count_tokens(prompt) <= budget:
            return prompt
        return self._clip_memory_section(prompt, budget)

    def _clip_memory_section(self, prompt: str, budget: int) -> str:
        """优先压缩 memory 段（``## 跨会话记忆`` → 下一个一/二级标题）；不够再截尾部。"""
        idx = prompt.find(_MEMORY_MARKER)
        if idx != -1:
            body_start = prompt.find("\n\n", idx)
            if body_start != -1:
                body_start += 2
                next_heading_match = re.search(r"\n#{1,2} ", prompt[body_start:])
                seg_end = (
                    body_start + next_heading_match.start()
                    if next_heading_match is not None
                    else len(prompt)
                )
                prefix = prompt[:body_start]
                suffix = prompt[seg_end:]
                body = prompt[body_start:seg_end]
                mark_tokens = count_tokens(f"\n{_CLIPPED_MARK}")
                body_budget = (
                    budget - count_tokens(prefix) - count_tokens(suffix) - mark_tokens
                )
                if body_budget > 0:
                    clipped = truncate_to_tokens(body, body_budget)
                else:
                    clipped = f"（{_MEMORY_MARKER} 内容已裁剪）\n"
                candidate = prefix + clipped + suffix
                if count_tokens(candidate) <= budget:
                    return candidate
        return truncate_to_tokens(prompt, budget)

    # ---- Part 2：入列工具裁剪 + 双水位线 Summarize & Trim ----

    def _process_body(
        self,
        system_msg: Message,
        body: list[Message],
        *,
        user_input: str | None,
        tools: list[dict[str, Any]] | None,
    ) -> list[Message]:
        msgs = list(body)

        # 1) 仅在有显式单条上限时提前裁剪。
        if self.max_tool_tokens is not None or self.tool_token_limits:
            msgs = self._clip_tool_outputs(msgs)

        # 2) 可选兼容阶段：仅当显式配置了 max_total_tool_tokens 时才提前丢弃旧工具组。
        if self.max_total_tool_tokens is not None:
            msgs = self._enforce_legacy_tool_total(msgs)

        # 3) 评估总 token（优先结合服务端真实 prompt_tokens + 新增增量）。
        total_tokens = self._estimate_total_tokens(system_msg, msgs, tools)
        trigger_tokens = int(self.input_budget * self._effective_trigger_ratio)

        # 有 LLM 时在 75% 高水位触发 Summarize+Trim；无 LLM 时仅在超硬预算时 Trim。
        should_summarize = self.llm is not None and total_tokens >= trigger_tokens
        over_hard_budget = total_tokens > self.input_budget

        if not should_summarize and not over_hard_budget:
            return msgs

        if should_summarize:
            compacted = self._summarize_and_trim(
                system_msg, msgs, user_input=user_input, tools=tools
            )
            if compacted is not None:
                return compacted
            # 摘要失败（如 API 异常/空返回）：若尚未超过硬预算，保留原样不误删历史。
            if not over_hard_budget:
                return msgs

        # 4) 纯 Trim 兜底：保证最终严格落在 input_budget 内。
        trimmed = self._hard_trim_to_budget(
            system_msg, msgs, user_input=user_input, tools=tools
        )
        self.reset_usage()
        return trimmed

    def _estimate_total_tokens(
        self,
        system_msg: Message,
        body: list[Message],
        tools: list[dict[str, Any]] | None,
    ) -> int:
        all_msgs = [system_msg, *body]
        tools_tokens = count_tools_tokens(tools)
        local_total = (
            sum(count_message_tokens(m) for m in all_msgs) + tools_tokens
        )
        if self._last_prompt_tokens is None:
            return local_total
        if len(all_msgs) < self._last_message_count:
            # 外部截断或重置了历史，放弃旧 usage 基准。
            self.reset_usage()
            return local_total
        delta = sum(
            count_message_tokens(m) for m in all_msgs[self._last_message_count :]
        )
        return self._last_prompt_tokens + delta

    def _tool_name_map(self, msgs: list[Message]) -> dict[str, str]:
        """建立 tool_call_id → tool_name 映射，用于按工具名选取单条上限与裁剪策略。"""
        mapping: dict[str, str] = {}
        for m in msgs:
            if m.role == "assistant" and m.tool_calls:
                for call in m.tool_calls:
                    cid = (call or {}).get("id")
                    name = ((call or {}).get("function") or {}).get("name")
                    if cid and name:
                        mapping[str(cid)] = str(name)
        return mapping

    def _limit_for_tool(self, tool_name: str | None) -> int | None:
        if self.max_tool_tokens == 0:
            return 0
        if tool_name and tool_name in self.tool_token_limits:
            return self.tool_token_limits[tool_name]
        return self.max_tool_tokens

    def _save_overflow(self, content: str, tool_call_id: str | None) -> str | None:
        """将超限工具原文落盘到 overflow_dir，返回路径字符串；失败静默返回 None。"""
        if self.overflow_dir is None or not content:
            return None
        try:
            self.overflow_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha1(content.encode("utf-8", errors="ignore")).hexdigest()[:8]
            raw_id = tool_call_id or "tool"
            safe_id = _SAFE_NAME_RE.sub("_", raw_id)[:48] or "tool"
            file_path = self.overflow_dir / f"{safe_id}_{digest}.txt"
            if not file_path.exists():
                file_path.write_text(content, encoding="utf-8")
            try:
                return str(file_path.relative_to(Path.cwd()))
            except ValueError:
                return str(file_path)
        except OSError:
            return None

    def _clip_tool_outputs(self, msgs: list[Message]) -> list[Message]:
        """按显式配置裁剪工具输出，已裁剪的消息保持稳定。"""
        name_map = self._tool_name_map(msgs)
        out = list(msgs)
        for i, m in enumerate(out):
            if m.role != "tool":
                continue
            tool_name = name_map.get(m.tool_call_id or "")
            limit = self._limit_for_tool(tool_name)
            if limit is None:
                continue
            if (m.metadata or {}).get("clipped") and (limit > 0 or not m.content):
                continue
            if count_tokens(m.content) <= limit:
                continue
            if _is_error_tool_message(m):
                continue

            out[i] = self._clip_tool_output(m, tool_name, limit)
        return out

    def _clip_tool_output(
        self, message: Message, tool_name: str | None, limit: int
    ) -> Message:
        text = message.content or ""
        overflow_path = self._save_overflow(text, message.tool_call_id) if limit > 0 else None
        if limit == 0:
            clipped = ""
        elif _is_diff_content(text):
            clipped = clip_diff_hunks(text, limit)
        elif tool_name == "read_file":
            clipped = clip_read_file_output(text, limit, overflow_path=overflow_path)
        else:
            hint = (
                f"完整输出已保存至 {overflow_path}，可按需用 read_file 查看"
                if overflow_path else None
            )
            clipped = clip_head_tail(text, limit, hint=hint)

        metadata = {**(message.metadata or {}), "clipped": True}
        if overflow_path:
            metadata["overflow_path"] = overflow_path
        return replace(message, content=clipped, metadata=metadata)

    def _enforce_legacy_tool_total(self, msgs: list[Message]) -> list[Message]:
        """兼容模式：仅当显式指定 max_total_tool_tokens 时执行旧版最早工具组淘汰。"""
        assert self.max_total_tool_tokens is not None
        out = list(msgs)
        while True:
            groups = self._collect_tool_pairs(out)
            if len(groups) <= 1:
                break
            tool_total = sum(
                count_message_tokens(out[i]) for group in groups for i in group
            )
            if tool_total <= self.max_total_tool_tokens:
                break
            for i in sorted(groups[0], reverse=True):
                del out[i]
        return out

    # ---- 双水位线 Summarize + Trim 核心实现 ----

    def _summarize_and_trim(
        self,
        system_msg: Message,
        msgs: list[Message],
        *,
        user_input: str | None,
        tools: list[dict[str, Any]] | None,
    ) -> list[Message] | None:
        """在 75% 高水位执行 Summarize+Trim，力求将整体压至 30% 目标水位以下。

        返回压缩后的 body 消息列表；若无法摘要或 LLM 失败返回 None（交上层降级）。
        """
        units = self._split_semantic_units(msgs)
        if len(units) <= 1:
            return None

        protected_unit_idx = self._find_protected_user_unit(units, user_input)
        to_summarize_idxs, preserved_idxs = self._partition_units(
            units, protected_unit_idx
        )
        if not to_summarize_idxs:
            return None

        # 固定开销（system + tools + 受保护保留段）。
        base_tokens = count_message_tokens(system_msg) + count_tools_tokens(tools)
        target_tokens = int(self.input_budget * self.compact_target_ratio)
        preserved_tokens = sum(
            self._unit_tokens(units[idx]) for idx in preserved_idxs
        )

        # 为增量摘要分配生成上限，力求压到 30% 以下。
        avail_for_summary = max(256, target_tokens - base_tokens - preserved_tokens)
        summary_budget = min(self.summary_max_tokens, avail_for_summary)

        to_summarize_msgs = [m for idx in to_summarize_idxs for m in units[idx]]
        summary_text = self._generate_summary(to_summarize_msgs, summary_budget)
        if not summary_text:
            return None

        # 二次防超长：确保摘要自身不越过 summary_budget。
        if count_tokens(summary_text) > summary_budget:
            summary_text = truncate_to_tokens(summary_text, summary_budget)

        summary_msg = Message(
            role="user",
            content=f"{SUMMARY_PREFIX}\n\n{summary_text}",
            metadata={"is_context_summary": True},
        )

        # 组装候选单元：[summary_msg] + preserved_units（保持原相对顺序）。
        kept_units: list[tuple[bool, list[Message]]] = [(False, [summary_msg])]
        for idx in preserved_idxs:
            is_protected = idx == protected_unit_idx
            kept_units.append((is_protected, list(units[idx])))

        # 目标水位收敛：若仍高于 30%，优先从保留段最早的非受保护单元逐步 trim
        # （保留摘要、当前用户输入、以及至少最后 1 个最新活跃单元）。
        kept_units = self._converge_to_target(
            kept_units, base_tokens=base_tokens, target_tokens=target_tokens
        )

        result = [m for _, unit in kept_units for m in unit]

        # 硬预算兜底：极端小预算下仍必须落在 input_budget 内。
        if base_tokens + sum(count_message_tokens(m) for m in result) > self.input_budget:
            result = self._hard_trim_to_budget(
                system_msg, result, user_input=user_input, tools=tools
            )

        # 更新防抖水位与状态统计。
        post_tokens = base_tokens + sum(count_message_tokens(m) for m in result)
        post_ratio = post_tokens / self.input_budget
        if post_ratio <= self.compact_target_ratio:
            self._effective_trigger_ratio = self.compact_trigger_ratio
        else:
            self._effective_trigger_ratio = min(
                0.95, max(self.compact_trigger_ratio, post_ratio + 0.15)
            )

        self.reset_usage()
        self.compaction_count += 1
        self.last_summary = summary_text
        return result

    def _partition_units(
        self,
        units: list[list[Message]],
        protected_unit_idx: int | None,
    ) -> tuple[list[int], list[int]]:
        """将语义单元划分为「待摘要区」和「最近保留区」。

        规则：
        - 从末尾往前挑选最多 ``keep_recent_groups`` 个单元作为近期保留尾部，
          且非受保护单元累计 token 不超过 ``recent_budget_ratio * input_budget``；
        - 始终至少保留最后 1 个最新单元（最新活跃状态不立即丢弃）；
        - 受保护的当前 ``user_input`` 所在单元始终进入保留区，永不被摘要吞掉。
        """
        tail_budget = max(0, int(self.input_budget * self.recent_budget_ratio))
        preserved: set[int] = set()
        if protected_unit_idx is not None:
            preserved.add(protected_unit_idx)

        used_tail_tokens = 0
        tail_count = 0
        for idx in range(len(units) - 1, -1, -1):
            if idx in preserved:
                tail_count += 1
                if tail_count >= self.keep_recent_groups:
                    break
                continue
            u_tokens = self._unit_tokens(units[idx])
            # 至少保留最后一个活跃单元（除非整个列表只有 1 个单元）。
            if idx == len(units) - 1 and tail_count == 0:
                preserved.add(idx)
                used_tail_tokens += u_tokens
                tail_count += 1
                continue
            if tail_count >= self.keep_recent_groups:
                break
            if used_tail_tokens + u_tokens > tail_budget:
                break
            preserved.add(idx)
            used_tail_tokens += u_tokens
            tail_count += 1

        # 如果所有单元都被划进了保留区，强制让最早的非受保护单元进入待摘要区。
        if len(preserved) == len(units):
            for idx in range(len(units) - 1):
                if idx != protected_unit_idx:
                    preserved.discard(idx)
                    break

        to_summarize = [i for i in range(len(units)) if i not in preserved]
        preserved_sorted = sorted(preserved)
        return to_summarize, preserved_sorted

    def _converge_to_target(
        self,
        kept_units: list[tuple[bool, list[Message]]],
        *,
        base_tokens: int,
        target_tokens: int,
    ) -> list[tuple[bool, list[Message]]]:
        """若摘要 + 保留段仍高于 30% 目标水位，收缩较早的非受保护保留单元。"""
        out = list(kept_units)

        def total_now() -> int:
            return base_tokens + sum(self._unit_tokens(u) for _, u in out)

        # index 0 是刚生成的 summary_msg，最后 1 个元素是最新活跃单元；
        # 仅在中间存在可收缩的非受保护旧单元时才继续 trim。
        while total_now() > target_tokens and len(out) > 2:
            drop_idx = None
            for i in range(1, len(out) - 1):
                is_protected, _ = out[i]
                if not is_protected:
                    drop_idx = i
                    break
            if drop_idx is None:
                break
            del out[drop_idx]
        return out

    def _load_compact_prompt(self) -> str:
        path = self.prompts_dir / "context_compact_prompt.md"
        try:
            text = path.read_text(encoding="utf-8").strip()
            return text or _FALLBACK_COMPACT_PROMPT
        except OSError:
            return _FALLBACK_COMPACT_PROMPT

    def _render_compact_transcript(self, msgs: list[Message]) -> str:
        """将待压缩的历史消息渲染为紧凑文本供 LLM 增量摘要。"""
        lines: list[str] = []
        for m in msgs:
            if _is_summary_message(m):
                lines.append((m.content or "").strip())
                continue
            if m.role == "tool":
                content = m.content or ""
                meta = m.metadata or {}
                error_type = meta.get("error_type")
                if error_type or content.startswith("ToolError["):
                    lines.append(f"→ 工具错误[{error_type or '?'}]：{content[:800]}")
                elif meta.get("partial"):
                    lines.append(f"→ 工具结果（部分执行）：{content[:800]}")
                else:
                    lines.append(f"→ 工具结果：{content[:600]}")
                continue
            if m.role == "assistant" and m.tool_calls:
                text = (m.content or "").strip()
                if text:
                    lines.append(f"assistant: {text[:400]}")
                for call in m.tool_calls:
                    fn = (call or {}).get("function") or {}
                    args_str = str(fn.get("arguments") or "{}")
                    lines.append(f"[{fn.get('name', '?')}] {args_str[:300]}")
                continue
            content = (m.content or "").strip()
            if content:
                limit = 2000 if m.role == "user" else 1200
                if len(content) > limit:
                    content = content[:limit] + "…（已省略）"
                lines.append(f"{m.role}: {content}")

        transcript = "\n".join(lines)
        if len(transcript) > _MAX_COMPACT_TRANSCRIPT_CHARS:
            # 尽量保留开头（含已有旧摘要与初始目标）和结尾（最新进展）。
            head_chars = int(_MAX_COMPACT_TRANSCRIPT_CHARS * 0.4)
            tail_chars = _MAX_COMPACT_TRANSCRIPT_CHARS - head_chars
            transcript = (
                transcript[:head_chars]
                + "\n…（中间过长对话已省略）…\n"
                + transcript[-tail_chars:]
            )
        return transcript

    def _generate_summary(
        self, msgs: list[Message], max_new_tokens: int
    ) -> str | None:
        if self.llm is None or not msgs:
            return None
        transcript = self._render_compact_transcript(msgs)
        if not transcript.strip():
            return None
        system_prompt = self._load_compact_prompt()
        try:
            resp = self.llm.complete(
                [
                    Message(role="system", content=system_prompt),
                    Message(role="user", content=transcript),
                ],
                max_new_tokens=max_new_tokens,
            )
        except Exception:
            return None
        text = _strip_code_fence(resp.text or "").strip()
        return text or None

    # ---- 硬预算兜底 Trim（与原阶段 3/4 同构，保证配对完整与当前用户输入不丢） ----

    def _hard_trim_to_budget(
        self,
        system_msg: Message,
        msgs: list[Message],
        *,
        user_input: str | None,
        tools: list[dict[str, Any]] | None,
    ) -> list[Message]:
        out = list(msgs)
        base_tokens = count_message_tokens(system_msg) + count_tools_tokens(tools)
        protected_contents = {user_input} if user_input is not None else None
        fallback_protected_idx = (
            self._last_user_index(out) if protected_contents is None else None
        )

        def total_now() -> int:
            return base_tokens + sum(count_message_tokens(m) for m in out)

        # 阶段 A：优先丢弃最早的普通非 tool 消息（保护带 tool_calls 的 assistant、
        # 受保护 user 以及刚生成的上下文摘要）。
        while total_now() > self.input_budget:
            idx = self._oldest_droppable(
                out,
                protected_contents=protected_contents,
                protected_index=fallback_protected_idx,
                skip_summary=True,
            )
            if idx is None:
                break
            del out[idx]
            if fallback_protected_idx is not None and idx < fallback_protected_idx:
                fallback_protected_idx -= 1

        # 阶段 B：非 tool 删光仍超 → 整组丢弃最早工具组（始终保留最新一组）。
        while total_now() > self.input_budget:
            groups = self._collect_tool_pairs(out)
            if len(groups) <= 1:
                break
            for i in sorted(groups[0], reverse=True):
                del out[i]

        # 阶段 C：极端兜底 → 仍超预算时才丢弃摘要消息。
        while total_now() > self.input_budget:
            idx = self._oldest_droppable(
                out,
                protected_contents=protected_contents,
                protected_index=fallback_protected_idx,
                skip_summary=False,
            )
            if idx is None:
                break
            del out[idx]
            if fallback_protected_idx is not None and idx < fallback_protected_idx:
                fallback_protected_idx -= 1

        excess = total_now() - self.input_budget
        if excess > 0:
            self._fit_latest_tool_group(out, excess)
        return out

    def _fit_latest_tool_group(self, msgs: list[Message], excess: int) -> None:
        """最新工具组单独超窗时，按剩余窗口裁剪结果，保留调用配对。"""
        groups = self._collect_tool_pairs(msgs)
        if not groups:
            return

        group = groups[-1]
        tool_names = self._tool_name_map(msgs)
        results = sorted(group[1:], key=lambda i: count_tokens(msgs[i].content), reverse=True)
        for i in results:
            message = msgs[i]
            original_size = count_tokens(message.content)
            limit = max(0, original_size - excess)
            cropped = self._clip_tool_output(
                message, tool_names.get(message.tool_call_id or ""), limit
            )
            size = count_tokens(cropped.content)
            if size > limit:
                # 格式化后的裁剪结果可能超过预算，退回通用头尾裁剪。
                hint = cropped.metadata.get("overflow_path")
                text = clip_head_tail(
                    message.content or "", limit,
                    hint=f"完整输出：{hint}" if hint else None,
                )
                cropped = replace(cropped, content=text)
                size = count_tokens(text)
            if size > limit:
                marker = _CLIPPED_MARK if count_tokens(_CLIPPED_MARK) <= limit else ""
                cropped = replace(cropped, content=marker)
                size = count_tokens(marker)
            msgs[i] = cropped
            excess -= original_size - size
            if excess <= 0:
                return

        # 调用声明自身也超窗时，整组移除以避免留下孤立消息。
        for i in reversed(group):
            del msgs[i]

    # ---- 语义单元与工具配对辅助 ----

    @staticmethod
    def _unit_tokens(unit: list[Message]) -> int:
        return sum(count_message_tokens(m) for m in unit)

    def _split_semantic_units(self, msgs: list[Message]) -> list[list[Message]]:
        """把消息列表切分为原子语义单元（工具组不可拆散，普通消息单条成组）。"""
        units: list[list[Message]] = []
        i = 0
        while i < len(msgs):
            m = msgs[i]
            if m.role == "assistant" and m.tool_calls:
                call_ids = {(call or {}).get("id") for call in m.tool_calls}
                unit = [m]
                j = i + 1
                while j < len(msgs) and msgs[j].role == "tool":
                    if msgs[j].tool_call_id in call_ids:
                        unit.append(msgs[j])
                        j += 1
                    else:
                        break
                units.append(unit)
                i = j
                continue
            units.append([m])
            i += 1
        return units

    @staticmethod
    def _find_protected_user_unit(
        units: list[list[Message]], user_input: str | None
    ) -> int | None:
        """定位当前受保护用户输入所在的语义单元索引（优先从后往前匹配）。"""
        if user_input is not None:
            for i in range(len(units) - 1, -1, -1):
                if (
                    len(units[i]) == 1
                    and units[i][0].role == "user"
                    and not _is_summary_message(units[i][0])
                    and units[i][0].content == user_input
                ):
                    return i
        for i in range(len(units) - 1, -1, -1):
            if (
                len(units[i]) == 1
                and units[i][0].role == "user"
                and not _is_summary_message(units[i][0])
            ):
                return i
        return None

    @staticmethod
    def _last_user_index(msgs: list[Message]) -> int | None:
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].role == "user" and not _is_summary_message(msgs[i]):
                return i
        return None

    def _oldest_droppable(
        self,
        msgs: list[Message],
        protected_contents: set[str] | None = None,
        protected_index: int | None = None,
        skip_summary: bool = False,
    ) -> int | None:
        """最早的、可安全丢弃的非 tool 消息索引；无则返回 None。"""
        for i, m in enumerate(msgs):
            if m.role == "system" or m.role == "tool":
                continue
            if m.role == "assistant" and m.tool_calls:
                continue
            if skip_summary and _is_summary_message(m):
                continue
            if protected_index is not None and i == protected_index:
                continue
            if (
                protected_contents
                and m.role == "user"
                and not _is_summary_message(m)
                and m.content in protected_contents
            ):
                continue
            return i
        return None

    def _collect_tool_pairs(self, msgs: list[Message]) -> list[list[int]]:
        """按出现顺序收集工具调用组：每个组 = [assistant 声明, *配对 tool 结果]。"""
        groups: list[list[int]] = []
        i = 0
        while i < len(msgs):
            m = msgs[i]
            if m.role == "assistant" and m.tool_calls:
                call_ids = {(call or {}).get("id") for call in m.tool_calls}
                group = [i]
                j = i + 1
                while j < len(msgs) and msgs[j].role == "tool":
                    if msgs[j].tool_call_id in call_ids:
                        group.append(j)
                    j += 1
                groups.append(group)
                i = j
                continue
            i += 1
        return groups
