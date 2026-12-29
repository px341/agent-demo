"""上下文压缩测试：三部分预算（system+memory / session history / 用户输入）。

覆盖：
- 预算充足零改动；用户输入永不压缩；
- system 超限时优先压缩 memory 段；
- 单条 tool 输出超限 → 开头+结尾各半 + 裁剪标记，配对保持；
- tool 总量超限 → 最早 tool 对整对丢弃、最近保留；
- 非 tool 强压缩 → 丢最早 user/纯文本 assistant，保护 tool 链；
- 兜底阶段才丢 tool 对；无孤儿消息；相对顺序保持；
- AgentLoop 注入 composer 后 run() 生效；composer=None 原逻辑不变。
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myagent.agent_config import AgentParams, Message
from myagent.agent_loop import AgentLoop
from myagent.context import SUMMARY_PREFIX, ContextComposer
from myagent.context.tokens import (
    clip_head_tail,
    clip_read_file_output,
    count_message_tokens,
    count_tokens,
    count_tools_tokens,
    truncate_to_tokens,
)
from myagent.contracts import (
    AgentRequest,
    AgentResponse,
    LLMResponse,
    StepRecord,
    StopReason,
)


def make_composer(
    max_input=4000,
    max_output=500,
    max_tool_tokens=400,
    max_total_tool_tokens=1000,
) -> ContextComposer:
    return ContextComposer(
        max_input_tokens=max_input,
        max_output_tokens=max_output,
        max_tool_tokens=max_tool_tokens,
        max_total_tool_tokens=max_total_tool_tokens,
    )


def tool_pair(prefix: str = "t1", obs: str = "结果") -> tuple[Message, Message]:
    """构造一对 (assistant tool_calls 声明, tool 结果) 消息。"""
    assistant = Message(
        role="assistant",
        content=f'{{"action": "tool_call", "tool": "read_file"}}',
        tool_calls=[
            {
                "id": f"call_{prefix}",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "a.py"}',
                },
            }
        ],
    )
    result = Message(role="tool", content=obs, tool_call_id=f"call_{prefix}")
    return assistant, result


def make_big_diff(num_hunks: int = 6) -> str:
    """构造一个多 hunk 的 unified diff（同一文件头，每 hunk 含可识别首末行）。"""
    blocks: list[str] = [
        "diff --git a/a.py b/a.py",
        "--- a/a.py",
        "+++ b/a.py",
    ]
    for i in range(num_hunks):
        blocks.extend(
            [
                f"@@ -{i*10},5 +{i*10},5 @@ hunk_{i}",
                f"-old_{i}",
                f"+new_{i}",
                *(f"ctx_{i}_{j:03d}" for j in range(80)),
            ]
        )
    return "\n".join(blocks)


class TokensTest(unittest.TestCase):
    """token 计数与裁剪工具。"""

    def test_count_tokens_empty_and_text(self):
        self.assertEqual(count_tokens(""), 0)
        self.assertEqual(count_tokens(None), 0)
        self.assertGreater(count_tokens("hello world"), 0)
        # 中文也走 cl100k 分词，token 数 > 0。
        self.assertGreater(count_tokens("你好世界"), 0)

    def test_truncate_to_tokens_keeps_head(self):
        text = "A" * 1000
        clipped = truncate_to_tokens(text, 50)
        self.assertIn("已裁剪", clipped)
        self.assertLess(count_tokens(clipped), 100)
        self.assertTrue(clipped.startswith("AAA"))

    def test_truncate_within_budget_unchanged(self):
        text = "short"
        self.assertEqual(truncate_to_tokens(text, 1000), text)

    def test_clip_head_tail_keeps_both_ends(self):
        text = "头" + "中" * 2000 + "尾"
        clipped = clip_head_tail(text, 100)
        self.assertIn("已裁剪", clipped)
        self.assertLess(count_tokens(clipped), 200)
        self.assertTrue(clipped.startswith("头"))
        self.assertTrue(clipped.endswith("尾"))

    def test_clip_head_tail_zero_budget(self):
        self.assertEqual(clip_head_tail("abc", 0), "")


class ComposeThreePartTest(unittest.TestCase):
    """三部分结构：system + history + user。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_budget_sufficient_returns_unchanged(self):
        c = make_composer()
        hist = [Message(role="user", content="旧问题"), Message(role="assistant", content="旧回答")]
        out = c.compose("system prompt", hist, "新问题")
        self.assertEqual([m.role for m in out], ["system", "user", "assistant", "user"])
        self.assertEqual(out[1].content, "旧问题")
        self.assertEqual(out[2].content, "旧回答")
        self.assertEqual(out[3].content, "新问题")

    def test_user_input_never_compressed(self):
        c = make_composer(max_input=200, max_output=50)
        user_input = "非常重要的用户输入" * 100  # 远超预算
        out = c.compose("x", [], user_input)
        self.assertEqual(out[-1].content, user_input)  # 完整保留

    def test_user_input_not_modified_when_present_with_history(self):
        c = make_composer(max_input=200, max_output=50)
        hist = [Message(role="user", content="H" * 100)]
        user_input = "最终问题"
        out = c.compose("x", list(hist), user_input)
        self.assertEqual(out[-1].content, "最终问题")

    def test_inputs_not_mutated(self):
        c = make_composer(max_input=200, max_output=50)
        hist = [Message(role="user", content="H" * 1000)]
        hist_snapshot = [(m.role, m.content) for m in hist]
        out = c.compose("system", hist, "u")
        self.assertEqual([(m.role, m.content) for m in hist], hist_snapshot)
        # 返回列表是全新对象。
        self.assertIsNot(out[1], hist[0])


class SystemCompressionTest(unittest.TestCase):
    """Part 1：memory 段优先压缩。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _prompt_with_memory(self, memory_body: str) -> str:
        return "## 跨会话记忆\n\n" + memory_body + "\n\n## 工作环境与角色\n\n环境内容"

    def test_system_within_budget_unchanged(self):
        c = make_composer()
        prompt = self._prompt_with_memory("短记忆")
        out = c.compose(prompt, [], "u")
        self.assertEqual(out[0].content, prompt)

    def test_memory_section_compressed_first(self):
        c = make_composer(max_input=350, max_output=50)
        prompt = self._prompt_with_memory("记忆" * 500)  # 大记忆段 + 小环境段
        out = c.compose(prompt, [], "u")
        system = out[0].content
        # 环境段（"工作环境与角色" 标题）保留，memory 段被压缩。
        self.assertIn("工作环境与角色", system)
        self.assertIn("已裁剪", system)
        # 压缩后 system 落在预算内（预算 = 350 - 50 = 300）。
        self.assertLessEqual(count_tokens(system), 300)

    def test_system_without_memory_truncated_tail(self):
        c = make_composer(max_input=300, max_output=50)
        prompt = "开头\n\n" + "填充" * 1000 + "\n\n结尾"
        out = c.compose(prompt, [], "u")
        self.assertIn("已裁剪", out[0].content)
        self.assertTrue(out[0].content.startswith("开头"))


class ToolClippingTest(unittest.TestCase):
    """阶段 1：单条 tool 输出裁剪。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_oversized_tool_output_clipped_head_tail(self):
        c = make_composer(max_tool_tokens=100, max_total_tool_tokens=1000)
        assistant, result = tool_pair("a", "头" + "中" * 2000 + "尾")
        out = c.compose("s", [assistant, result], "u")
        tool = [m for m in out if m.role == "tool"][0]
        self.assertIn("已裁剪", tool.content)
        self.assertTrue(tool.content.startswith("头"))
        self.assertTrue(tool.content.endswith("尾"))
        # 配对保持：tool_call_id 与 assistant 的 tool_calls 声明一致。
        assistant_msg = [m for m in out if m.role == "assistant"][0]
        self.assertEqual(tool.tool_call_id, assistant_msg.tool_calls[0]["id"])

    def test_small_tool_output_unchanged(self):
        c = make_composer(max_tool_tokens=1000)
        assistant, result = tool_pair("a", "小结果")
        out = c.compose("s", [assistant, result], "u")
        self.assertEqual([m for m in out if m.role == "tool"][0].content, "小结果")

    def test_clip_does_not_touch_assistant_calls_declaration(self):
        c = make_composer(max_tool_tokens=50, max_total_tool_tokens=1000)
        assistant, result = tool_pair("a", "X" * 2000)
        out = c.compose("s", [assistant, result], "u")
        assistant_msg = [m for m in out if m.role == "assistant"][0]
        self.assertEqual(assistant_msg.tool_calls[0]["id"], "call_a")
        self.assertEqual(
            assistant_msg.tool_calls[0]["function"]["name"], "read_file"
        )

    def test_error_tool_output_not_clipped(self):
        # 错误类 tool 输出（带 error_type metadata）是模型修正的关键依据：
        # 即使超预算也原样保留，不裁剪头尾。
        c = make_composer(max_tool_tokens=100, max_total_tool_tokens=1000)
        err_text = "ToolError[PermissionError]: 路径越界（禁止访问工作目录之外）" + "细节" * 400
        assistant, result = tool_pair("e", err_text)
        result.metadata = {"error_type": "PermissionError"}
        out = c.compose("s", [assistant, result], "u")
        tool = [m for m in out if m.role == "tool"][0]
        self.assertEqual(tool.content, err_text)

    def test_error_tool_output_not_clipped_by_content_prefix(self):
        # 无 metadata 时，按 content 前缀 ToolError[ 识别（与摘要渲染同一判据）。
        c = make_composer(max_tool_tokens=100, max_total_tool_tokens=1000)
        err_text = "ToolError[TimeoutError]: 命令执行超过 30 秒" + "x" * 500
        assistant, result = tool_pair("e2", err_text)
        out = c.compose("s", [assistant, result], "u")
        tool = [m for m in out if m.role == "tool"][0]
        self.assertEqual(tool.content, err_text)

    def test_diff_output_clipped_by_hunks_kept_intact(self):
        # git diff 输出超预算 → hunk 对齐裁剪：保留下来的每个 hunk 都完整
        # （@@ 头 + 全部内容行），而不是头尾各半把 hunk 从中间切开。
        c = make_composer(max_tool_tokens=600, max_total_tool_tokens=50000)
        big = make_big_diff(6)
        self.assertGreater(count_tokens(big), 600)
        assistant, result = tool_pair("d", big)
        out = c.compose("s", [assistant, result], "u")
        tool = [m for m in out if m.role == "tool"][0]
        self.assertIn("已裁剪", tool.content)
        # 每个保留下来的 @@ hunk 头，其完整内容（含末行）必须都在——hunk 不被切碎。
        kept = 0
        for i in range(6):
            if f"@@ -{i*10}" in tool.content:
                kept += 1
                self.assertIn(
                    f"ctx_{i}_079", tool.content,
                    f"hunk {i} 被从中间切开（头在但内容不完整）",
                )
        self.assertGreaterEqual(kept, 1)
        self.assertLess(kept, 6)  # 预算有限，必有 hunk 被裁剪掉


class ToolBudgetDropTest(unittest.TestCase):
    """阶段 2：tool 总量超限 → 丢弃最早 tool 对。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_oldest_tool_pair_dropped_recent_kept(self):
        c = make_composer(
            max_input=4000, max_output=100,
            max_tool_tokens=10000, max_total_tool_tokens=200,
        )
        a1, r1 = tool_pair("a", "A" * 500)  # 早期大结果
        a2, r2 = tool_pair("b", "B" * 500)  # 最近大结果
        out = c.compose("s", [a1, r1, a2, r2], "u")
        # 最早的 a1/r1 对被丢，最近的 b 保留。
        self.assertNotIn("call_a", {m.tool_call_id for m in out if m.role == "tool"})
        self.assertIn("call_b", {m.tool_call_id for m in out if m.role == "tool"})
        self.assertTrue(all(m.role != "assistant" or not m.tool_calls or m.tool_calls[0]["id"] != "call_a" for m in out))

    def test_no_orphan_tool_messages(self):
        c = make_composer(max_input=4000, max_output=100, max_total_tool_tokens=100)
        a1, r1 = tool_pair("a", "A" * 500)
        a2, r2 = tool_pair("b", "B" * 500)
        out = c.compose("s", [a1, r1, a2, r2], "u")
        roles = [m.role for m in out]
        # 不允许出现孤儿 tool（前面没有配对的 assistant tool_calls）。
        self.assertFalse(
            any(
                m.role == "tool"
                and not any(
                    mm.role == "assistant" and mm.tool_calls
                    for mm in out[: i]
                )
                for i, m in enumerate(out)
            )
        )


class NonToolCompressionTest(unittest.TestCase):
    """阶段 3：非 tool 强压缩（丢最早 user / 纯文本 assistant）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_oldest_non_tool_dropped_tool_chain_protected(self):
        # 构造：早期 user → 早期纯文本 assistant → tool 对 → 最近 user。
        c = make_composer(
            max_input=2000, max_output=100,
            max_tool_tokens=1000, max_total_tool_tokens=2000,
        )
        msgs = [
            Message(role="user", content="早期问题" + "E" * 400),
            Message(role="assistant", content="早期回答" + "F" * 400),
            *tool_pair("a", "G" * 100),
            Message(role="user", content="最近问题"),
        ]
        out = c.compose("s", msgs, "u")
        # 最早 user 和纯文本 assistant 被丢；tool 对与最近 user 保留。
        self.assertNotIn("早期问题", [m.content for m in out])
        self.assertNotIn("早期回答", [m.content for m in out])
        self.assertIn("call_a", {m.tool_call_id for m in out if m.role == "tool"})
        self.assertIn("最近问题", [m.content for m in out])

    def test_assistant_with_tool_calls_not_dropped_in_phase3(self):
        c = make_composer(
            max_input=1500, max_output=100,
            max_tool_tokens=10000, max_total_tool_tokens=10000,
        )
        assistant, result = tool_pair("a", "结果" * 300)
        old_user = Message(role="user", content="问题" * 200)
        out = c.compose("s", [old_user, assistant, result], "u")
        # 带 tool_calls 的 assistant 声明保留（tool 链完整性）。
        self.assertTrue(
            any(m.role == "assistant" and m.tool_calls for m in out)
        )


class ComposeIntegrationTest(unittest.TestCase):
    """AgentLoop 注入 composer 后生效；composer=None 原逻辑不变。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _fake_llm(self, outputs):
        class Fake:
            calls = []

            def complete(self, messages, *, tools=None, max_new_tokens=None):
                self.calls.append(list(messages))
                return LLMResponse(text=outputs.pop(0))

        return Fake()

    def test_loop_with_composer_compresses(self):
        llm = self._fake_llm(["ok"])
        params = AgentParams(cwd=str(self.tmp.name), max_input_tokens=200, max_output_tokens=50)
        composer = ContextComposer(
            max_input_tokens=params.max_input_tokens,
            max_output_tokens=params.max_output_tokens,
            max_tool_tokens=20,
            max_total_tool_tokens=50,
        )
        loop = AgentLoop(params, llm=llm, composer=composer)
        loop.run(AgentRequest(user_input="u"))
        msgs = llm.calls[0]
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[-1].content, "u")

    def test_loop_without_composer_unchanged(self):
        llm = self._fake_llm(["ok"])
        params = AgentParams(cwd=str(self.tmp.name))
        loop = AgentLoop(params, llm=llm)
        loop.run(AgentRequest(user_input="u"))
        msgs = llm.calls[0]
        self.assertEqual([m.role for m in msgs], ["system", "user"])

    def test_loop_with_composer_default_params_zero_change(self):
        # 默认参数 + 小历史：composer 预算充足 → 消息与不注入时一致。
        llm = self._fake_llm(["ok"])
        params = AgentParams(cwd=str(self.tmp.name))
        composer = ContextComposer(
            max_input_tokens=params.max_input_tokens,
            max_output_tokens=params.max_output_tokens,
            max_tool_tokens=params.max_tool_tokens,
            max_total_tool_tokens=params.max_total_tool_tokens,
        )
        loop = AgentLoop(params, llm=llm, composer=composer)
        loop.run(AgentRequest(user_input="u"))
        msgs = llm.calls[0]
        self.assertEqual([m.role for m in msgs], ["system", "user"])


class BudgetRespectTest(unittest.TestCase):
    """压缩结果必须落在整体预算内（输入 - 输出预留）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_compose_result_within_budget(self):
        c = make_composer(max_input=1000, max_output=100)
        # 巨大的 history 必须被压进 900 token 预算。
        hist = [
            Message(role="user", content=f"问题{i}" + "中" * 50)
            for i in range(50)
        ]
        out = c.compose("s", hist, "u")
        total = sum(count_message_tokens(m) for m in out)
        self.assertLessEqual(total, 900)

    def test_recompress_result_within_budget(self):
        c = make_composer(max_input=1000, max_output=100)
        msgs = [
            Message(role="system", content="s"),
            *tool_pair("a", "结果" * 200),
            Message(role="user", content="问题" * 100),
        ]
        out = c.recompress(msgs)
        total = sum(count_message_tokens(m) for m in out)
        self.assertLessEqual(total, 900)

    def test_budget_zero_still_returns_system_and_user(self):
        # 极端预算下 system 可能被压到只剩开头，但 user 必须完整保留。
        c = ContextComposer(max_input_tokens=100, max_output_tokens=100)
        out = c.compose("x", [], "问题" * 100)
        self.assertEqual(out[0].role, "system")
        self.assertEqual(out[-1].content, "问题" * 100)


class OrderPreservationTest(unittest.TestCase):
    """压缩/丢弃必须保持消息相对顺序。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_relative_order_preserved_after_drop(self):
        c = make_composer(
            max_input=2000, max_output=100,
            max_tool_tokens=1000, max_total_tool_tokens=2000,
        )
        msgs = [
            Message(role="user", content="u1" + "中" * 300),
            Message(role="assistant", content="a1" + "中" * 300),
            *tool_pair("a", "t1"),
            Message(role="user", content="u2" + "中" * 300),
            Message(role="assistant", content="a2" + "中" * 300),
            *tool_pair("b", "t2"),
            Message(role="user", content="最近问题"),
        ]
        out = c.compose("s", msgs, "最近输入")
        body = out[1:-1]
        idx = 0
        for m in msgs:
            if idx >= len(body):
                break
            if body[idx].role == m.role and body[idx].content == m.content:
                idx += 1
        # 全部 body 消息都能按原序匹配到（子序列）。
        self.assertEqual(idx, len(body))

    def test_order_preserved_in_tool_pair_drop(self):
        c = make_composer(
            max_input=4000, max_output=100,
            max_tool_tokens=10000, max_total_tool_tokens=100,
        )
        a1, r1 = tool_pair("a", "A" * 500)
        a2, r2 = tool_pair("b", "B" * 500)
        a3, r3 = tool_pair("c", "C" * 500)
        out = c.compose("s", [a1, r1, a2, r2, a3, r3], "u")
        tool_ids = [m.tool_call_id for m in out if m.role == "tool"]
        # 保留的最近对，顺序仍正确。
        self.assertEqual(tool_ids, ["call_c"])


class EdgeCaseTest(unittest.TestCase):
    """极端参数防御。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_zero_tool_budget_clips_everything(self):
        c = make_composer(max_tool_tokens=0, max_total_tool_tokens=0)
        assistant, result = tool_pair("a", "内容")
        out = c.compose("s", [assistant, result], "u")
        # tool 结果被裁空但消息与配对仍在。
        tool = [m for m in out if m.role == "tool"]
        self.assertEqual(len(tool), 1)
        self.assertEqual(tool[0].content, "")

    def test_tiny_budget_still_returns_system_and_user(self):
        c = make_composer(max_input=30, max_output=5)
        out = c.compose("s" * 100, [], "u" * 100)
        # system + user 始终在（user 不可压缩，system 尽力保留）。
        self.assertEqual(out[0].role, "system")
        self.assertEqual(out[-1].role, "user")
        self.assertEqual(out[-1].content, "u" * 100)

    def test_no_history(self):
        c = make_composer()
        out = c.compose("s", [], "u")
        self.assertEqual([m.role for m in out], ["system", "user"])


class RecompressTest(unittest.TestCase):
    """recompress（每轮发给 LLM 前的压缩）：tool 约束必须无条件生效。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_oversized_tool_clipped_even_when_overall_within_budget(self):
        # 单条 tool 超限 → 必须裁剪，即使整体预算充足（独立约束）。
        c = make_composer(max_tool_tokens=100, max_total_tool_tokens=1000)
        msgs = [
            Message(role="system", content="s"),
            *tool_pair("a", "头" + "中" * 2000 + "尾"),
            Message(role="user", content="u"),
        ]
        out = c.recompress(msgs)
        tool = [m for m in out if m.role == "tool"][0]
        self.assertIn("已裁剪", tool.content)
        self.assertTrue(tool.content.startswith("头"))
        self.assertTrue(tool.content.endswith("尾"))

    def test_oldest_tool_pair_dropped_when_total_over_budget(self):
        # tool 总量超限 → 无条件丢最早对，即使整体预算充足。
        c = make_composer(
            max_input=4000, max_output=100,
            max_tool_tokens=10000, max_total_tool_tokens=200,
        )
        msgs = [
            Message(role="system", content="s"),
            *tool_pair("a", "A" * 500),
            *tool_pair("b", "B" * 500),
            Message(role="user", content="u"),
        ]
        out = c.recompress(msgs)
        tool_ids = {m.tool_call_id for m in out if m.role == "tool"}
        self.assertIn("call_b", tool_ids)
        self.assertNotIn("call_a", tool_ids)
        # 配对的 assistant 声明同样被移除。
        self.assertFalse(any(m.tool_calls for m in out if m.role == "assistant" and m.tool_calls[0]["id"] == "call_a"))

    def test_last_user_message_never_dropped(self):
        # 最后一条 user 是用户输入 → 即使极端预算也不丢（Part 3 铁律）。
        c = make_composer(max_input=200, max_output=50)
        msgs = [
            Message(role="system", content="s" * 200),
            Message(role="user", content="重要问题"),
        ]
        out = c.recompress(msgs)
        self.assertEqual(out[-1].role, "user")
        self.assertEqual(out[-1].content, "重要问题")
        self.assertEqual(out[0].role, "system")

    def test_first_message_system_kept(self):
        # 第一条 system 永不删除（保留但可能被截断）。
        c = make_composer(max_input=100, max_output=20)
        msgs = [
            Message(role="system", content="sys" * 100),
            *tool_pair("a", "结果"),
            Message(role="user", content="问题"),
        ]
        out = c.recompress(msgs)
        self.assertEqual(out[0].role, "system")

    def test_unchanged_when_within_budget(self):
        c = make_composer(max_tool_tokens=1000, max_total_tool_tokens=1000)
        msgs = [
            Message(role="system", content="s"),
            Message(role="user", content="旧"),
            Message(role="assistant", content="旧回答"),
            *tool_pair("a", "小结果"),
            Message(role="user", content="u"),
        ]
        out = c.recompress(msgs)
        self.assertEqual(len(out), len(msgs))
        self.assertEqual(
            [(m.role, m.content) for m in out],
            [(m.role, m.content) for m in msgs],
        )

    def test_system_untouched_by_recompress(self):
        # recompress 不重复压缩 system（其压缩在 compose 初始完成）。
        c = make_composer()
        system_text = "原样 system"
        msgs = [
            Message(role="system", content=system_text),
            Message(role="user", content="问题"),
        ]
        out = c.recompress(msgs)
        self.assertEqual(out[0].content, system_text)

    def test_no_orphan_after_recompress(self):
        c = make_composer(
            max_input=4000, max_output=100,
            max_tool_tokens=10000, max_total_tool_tokens=100,
        )
        msgs = [
            Message(role="system", content="s"),
            *tool_pair("a", "A" * 300),
            *tool_pair("b", "B" * 300),
            Message(role="user", content="u"),
        ]
        out = c.recompress(msgs)
        # 无孤儿 tool 结果（每个 tool 前面都有配对的 assistant 声明）。
        for i, m in enumerate(out):
            if m.role == "tool":
                self.assertTrue(
                    any(
                        mm.role == "assistant" and mm.tool_calls
                        for mm in out[:i]
                    ),
                    f"发现孤儿 tool 消息 {m.tool_call_id}",
                )

    def test_recompress_mutates_only_clipped_tool_content(self):
        # 裁剪只替换超限 tool 的 content 字符串；其余消息对象引用不变。
        c = make_composer(max_tool_tokens=50, max_total_tool_tokens=1000)
        small = Message(role="user", content="小消息")
        assistant, result = tool_pair("a", "X" * 2000)
        msgs = [
            Message(role="system", content="s"),
            small,
            assistant,
            result,
            Message(role="user", content="u"),
        ]
        out = c.recompress(msgs)
        # 未裁剪的消息是同一对象。
        self.assertIs(out[1], small)


class InTurnComposeTest(unittest.TestCase):
    """轮内集成：主循环每轮调 composer.recompress，tool 约束对累积消息生效。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _make(self, max_input=3000, max_output=100, max_tool=100, max_total=1000):
        return ContextComposer(
            max_input_tokens=max_input,
            max_output_tokens=max_output,
            max_tool_tokens=max_tool,
            max_total_tool_tokens=max_total,
        )

    class _FakeTools:
        def __init__(self, content):
            self.content = content

        def execute(self, name, args):
            return self.content

    class _FakeLLM:
        def __init__(self, outputs):
            self.outputs = list(outputs)
            self.calls = []  # 每次 complete 收到的 messages 快照

        def complete(self, messages, *, tools=None, max_new_tokens=None):
            self.calls.append(list(messages))
            return self.outputs.pop(0)

    def _tool_resp(self, name: str, call_id: str) -> LLMResponse:
        return LLMResponse(
            text="",
            tool_calls=[
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": '{"path": "x"}'},
                }
            ],
        )

    def test_later_turn_tool_result_is_clipped(self):
        # 回归：第二轮发给 LLM 的 tool 结果必须被裁剪（此前被绕过）。
        tools = self._FakeTools("X" * 5000)
        llm = self._FakeLLM(
            [self._tool_resp("read_file", "call_1"), LLMResponse(text="ok")]
        )
        params = AgentParams(cwd=str(self.tmp.name), max_turns=3)
        loop = AgentLoop(
            params, llm=llm, tools=tools, composer=self._make(max_input=6000)
        )
        resp = loop.run(AgentRequest(user_input="读文件"))
        self.assertEqual(resp.stop_reason, StopReason.FINAL_ANSWER)
        second_turn = llm.calls[1]
        tool_msgs = [m for m in second_turn if m.role == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("已裁剪", tool_msgs[0].content)
        self.assertLess(len(tool_msgs[0].content), 1000)
        # 配对保持。
        self.assertEqual(tool_msgs[0].tool_call_id, "call_1")

    def test_default_sends_full_tool_result_to_model_below_watermark(self):
        result = "文件内容 " * 6000
        tools = self._FakeTools(result)
        llm = self._FakeLLM(
            [self._tool_resp("read_file", "call_1"), LLMResponse(text="ok")]
        )
        params = AgentParams(cwd=str(self.tmp.name), max_turns=3)
        composer = ContextComposer(
            max_input_tokens=params.max_input_tokens,
            max_output_tokens=params.max_output_tokens,
            max_tool_tokens=params.max_tool_tokens,
            tool_token_limits=params.tool_token_limits,
            llm=llm,
        )
        loop = AgentLoop(params, llm=llm, tools=tools, composer=composer)

        response = loop.run(AgentRequest(user_input="读文件"))
        self.assertEqual(response.stop_reason, StopReason.FINAL_ANSWER)
        observation, = [m for m in llm.calls[1] if m.role == "tool"]
        self.assertEqual(observation.content, result)

    def test_later_turn_user_message_never_dropped(self):
        # 多轮会话中，当前用户输入（被 tool 对顶到中间）始终保留。
        tools = self._FakeTools("小结果")
        llm = self._FakeLLM(
            [self._tool_resp("read_file", "call_1"), LLMResponse(text="ok")]
        )
        params = AgentParams(cwd=str(self.tmp.name), max_turns=3)
        loop = AgentLoop(params, llm=llm, tools=tools, composer=self._make(max_input=3000))
        loop.run(AgentRequest(user_input="读文件"))
        second_turn = llm.calls[1]
        user_msgs = [m for m in second_turn if m.role == "user"]
        self.assertEqual(user_msgs[-1].content, "读文件")

    def test_multi_tool_turns_keep_only_recent(self):
        # 三轮 tool 调用后，总量超限只保留最近一对，且系统/用户输入仍在。
        tools = self._FakeTools("数据" * 200)  # 每条约 200 token
        llm = self._FakeLLM(
            [
                self._tool_resp("read_file", "call_1"),
                self._tool_resp("read_file", "call_2"),
                self._tool_resp("read_file", "call_3"),
                LLMResponse(text="done"),
            ]
        )
        params = AgentParams(cwd=str(self.tmp.name), max_turns=5)
        loop = AgentLoop(
            params, llm=llm, tools=tools,
            composer=self._make(max_input=6000, max_tool=10000, max_total=250),
        )
        loop.run(AgentRequest(user_input="读三个文件"))
        last_turn = llm.calls[-1]
        self.assertEqual(last_turn[0].role, "system")
        # 当前用户输入保留（被 tool 对顶到中间）。
        user_msgs = [m for m in last_turn if m.role == "user"]
        self.assertEqual(user_msgs[-1].content, "读三个文件")
        tool_ids = [m.tool_call_id for m in last_turn if m.role == "tool"]
        self.assertEqual(tool_ids, ["call_3"])  # 只保留最新一对
        self.assertFalse(
            any(
                m.role == "assistant" and m.tool_calls
                and m.tool_calls[0]["id"] in ("call_1", "call_2")
                for m in last_turn
            )
        )

    def test_recompress_disabled_when_composer_none(self):
        tools = self._FakeTools("X" * 5000)
        llm = self._FakeLLM(
            [self._tool_resp("read_file", "call_1"), LLMResponse(text="ok")]
        )
        params = AgentParams(cwd=str(self.tmp.name), max_turns=3)
        loop = AgentLoop(params, llm=llm, tools=tools, composer=None)
        loop.run(AgentRequest(user_input="读文件"))
        tool_msgs = [m for m in llm.calls[1] if m.role == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertNotIn("已裁剪", tool_msgs[0].content)
        self.assertEqual(len(tool_msgs[0].content), 5000)


class WatermarkSummarizeTrimTest(unittest.TestCase):
    """双水位线（75% → ≤30%）Summarize+Trim、防抖、入列裁剪与状态写回。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    class _SummaryLLM:
        def __init__(self, summary_text: str = "## 用户目标与约束\n- 保持进展", fail: bool = False):
            self.summary_text = summary_text
            self.fail = fail
            self.calls: list[tuple[list[Message], int | None]] = []

        def complete(self, messages, *, tools=None, max_new_tokens=None):
            self.calls.append((list(messages), max_new_tokens))
            if self.fail:
                raise RuntimeError("summary llm failed")
            return LLMResponse(text=self.summary_text)

    def test_default_params_match_new_policy(self):
        params = AgentParams()
        self.assertIsNone(params.max_tool_tokens)
        self.assertEqual(params.compact_trigger_ratio, 0.75)
        self.assertEqual(params.compact_target_ratio, 0.30)
        self.assertIsNone(params.max_total_tool_tokens)
        self.assertEqual(params.tool_token_limits, {})

    def test_latest_tool_result_larger_than_context_uses_remaining_budget(self):
        c = ContextComposer(max_input_tokens=12000, max_output_tokens=1000)
        assistant, result = tool_pair("big", "正文 " * 18000 + "结束标记")
        messages = [
            Message(role="system", content="system"),
            Message(role="user", content="读文件"),
            assistant,
            result,
        ]
        messages = c.recompress(messages, "读文件")
        self.assertLessEqual(sum(map(count_message_tokens, messages)), c.input_budget)
        self.assertEqual(messages[1].content, "读文件")
        self.assertIs(messages[2], assistant)
        self.assertEqual(messages[3].tool_call_id, result.tool_call_id)
        self.assertIn("结束标记", messages[3].content)
        self.assertGreater(count_tokens(messages[3].content), 3500)

    def test_below_75_percent_does_not_summarize(self):
        # 低于 75% 高水位 → 零改动直通，不调用摘要 LLM（保护 Prefix Cache）。
        llm = self._SummaryLLM()
        c = ContextComposer(
            max_input_tokens=2000,
            max_output_tokens=200,  # input_budget = 1800, 75% = 1350
            max_tool_tokens=2500,
            llm=llm,
            compact_trigger_ratio=0.75,
            compact_target_ratio=0.30,
        )
        hist = [
            Message(role="user", content="问题一" + "A" * 200),
            Message(role="assistant", content="回答一" + "B" * 200),
        ]
        out = c.compose("system", hist, "当前问题")
        self.assertEqual(len(llm.calls), 0)
        self.assertEqual(c.compaction_count, 0)
        self.assertEqual(len(out), 4)

    def test_at_75_percent_summarizes_below_30_and_waits_until_next_75(self):
        # 触达 75% → Summarize+Trim 压到 ≤30%，保护当前 user_input 与最近完整单元；
        # 压缩后写回继续追加，在下次到达 75% 前绝不重复摘要。
        llm = self._SummaryLLM(
            "## 用户目标与约束\n- 重构上下文\n## 当前进度与已做变更\n- 已完成早期步骤"
        )
        c = ContextComposer(
            max_input_tokens=2000,
            max_output_tokens=200,  # input_budget = 1800, 75% = 1350, 30% = 540
            max_tool_tokens=2500,
            llm=llm,
            compact_trigger_ratio=0.75,
            compact_target_ratio=0.30,
            keep_recent_groups=3,
            recent_budget_ratio=0.15,
            summary_max_tokens=300,
        )
        hist: list[Message] = []
        for i in range(6):
            hist.append(Message(role="user", content=f"历史问题{i}：" + "甲" * 120))
            hist.append(Message(role="assistant", content=f"历史回答{i}：" + "乙" * 120))
        a_recent, r_recent = tool_pair("recent", "近期工具结果")
        hist.extend([a_recent, r_recent])

        out = c.compose("system", hist, "当前重要输入")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(c.compaction_count, 1)
        # 摘要消息存在，当前用户输入完整保留，且压到 30%（540 token）以下。
        self.assertTrue(any(SUMMARY_PREFIX in (m.content or "") for m in out))
        self.assertEqual(out[-1].role, "user")
        self.assertEqual(out[-1].content, "当前重要输入")
        total = sum(count_message_tokens(m) for m in out)
        self.assertLessEqual(total, int(1800 * 0.30))
        # 配对完整：无孤儿 tool。
        for i, m in enumerate(out):
            if m.role == "tool":
                self.assertTrue(
                    any(mm.role == "assistant" and mm.tool_calls for mm in out[:i])
                )

        # 写回后的下一轮（低于 75%）→ 绝不再触发摘要。
        next_history = out[1:] + [Message(role="assistant", content="好的，已收到")]
        out2 = c.compose("system", next_history, "继续下一步")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(c.compaction_count, 1)
        self.assertEqual(out2[-1].content, "继续下一步")

        # 继续累积到再次超过 75% → 第二次触发增量合并（输入包含旧摘要）。
        grown = out2[1:]
        for i in range(6):
            grown.append(Message(role="user", content=f"第二阶段问题{i}：" + "丙" * 140))
            grown.append(Message(role="assistant", content=f"第二阶段回答{i}：" + "丁" * 140))
        out3 = c.compose("system", grown, "第三阶段输入")
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(c.compaction_count, 2)
        second_transcript = llm.calls[1][0][1].content
        self.assertIn(SUMMARY_PREFIX, second_transcript)
        self.assertEqual(out3[-1].content, "第三阶段输入")

    def test_debounce_prevents_repeated_compaction_when_30_unreachable(self):
        # 当固定开销（如大 system + 大 user_input）本身 > 30% 时，防抖水位抬高，
        # 下一轮小增量不会立刻二次摘要。
        llm = self._SummaryLLM("精简摘要")
        c = ContextComposer(
            max_input_tokens=2000,
            max_output_tokens=200,  # input_budget = 1800
            llm=llm,
            compact_trigger_ratio=0.75,
            compact_target_ratio=0.30,
        )
        big_user = "核心大需求" + "需" * 450  # 自身占 > 40%
        hist = [
            Message(role="user", content="早期" + "早" * 500),
            Message(role="assistant", content="早期回复" + "回" * 500),
        ]
        out1 = c.compose("system", hist, big_user)
        self.assertEqual(len(llm.calls), 1)
        # 下一轮仅追加很短消息，不应立即重触摘要。
        out2 = c.recompress(out1 + [Message(role="assistant", content="明白")], big_user)
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(out2[-1].content, "明白")

    def test_summary_failure_falls_back_gracefully(self):
        # 摘要 LLM 失败且未超硬预算 → 保留原样不误删；超硬预算 → 降级 Trim 兜底。
        llm = self._SummaryLLM(fail=True)
        c = ContextComposer(
            max_input_tokens=1000,
            max_output_tokens=100,  # input_budget = 900, 75% = 675
            llm=llm,
            compact_trigger_ratio=0.75,
            compact_target_ratio=0.30,
        )
        # 约 750 token（在 75%~100% 之间）：摘要失败后不误删。
        mid_hist = [
            Message(role="user", content="甲" * 200),
            Message(role="assistant", content="乙" * 200),
        ]
        out_mid = c.compose("s", mid_hist, "当前")
        self.assertEqual(len(out_mid), 4)

        # 远超 100% 硬预算：摘要失败后走硬 Trim 兜底并落在 900 以内。
        huge_hist = [Message(role="user", content=f"q{i}" + "中" * 80) for i in range(30)]
        out_huge = c.compose("s", huge_hist, "当前")
        self.assertLessEqual(sum(count_message_tokens(m) for m in out_huge), 900)
        self.assertEqual(out_huge[-1].content, "当前")

    def test_tool_limit_per_tool_and_overflow_file_and_read_file_line_hint(self):
        # 普通工具用 max_tool_tokens=200；read_file 覆写为 350 且给出省略行号提示；
        # 超限输出原文自动落盘到 overflow_dir，并标 clipped=True 避免二次改动。
        overflow_dir = Path(self.tmp.name) / ".storage" / "tool_outputs"
        c = ContextComposer(
            max_input_tokens=20000,
            max_output_tokens=1000,
            max_tool_tokens=120,
            tool_token_limits={"read_file": 220},
            overflow_dir=overflow_dir,
        )
        shell_a = Message(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_sh",
                    "type": "function",
                    "function": {"name": "run_shell", "arguments": '{"command": "pytest"}'},
                }
            ],
        )
        shell_r = Message(
            role="tool",
            content="START_LOG\n" + ("middle line content\n" * 400) + "FINAL_ERROR_TAIL",
            tool_call_id="call_sh",
        )
        read_lines = "\n".join(f"line_{i:03d} = {i}  # padding content here" for i in range(1, 201))
        read_a, read_r = tool_pair(
            "rf",
            f"myagent/demo.py（第 1-200 行，共 200 行）：\n{read_lines}",
        )
        out = c.compose("s", [shell_a, shell_r, read_a, read_r], "检查输出")
        tools_out = {m.tool_call_id: m for m in out if m.role == "tool"}

        # shell 按 3:7 裁剪，保留尾部错误且落盘可查。
        sh_msg = tools_out["call_sh"]
        self.assertTrue(sh_msg.metadata.get("clipped"))
        self.assertIn("FINAL_ERROR_TAIL", sh_msg.content)
        self.assertIn("完整输出已保存至", sh_msg.content)
        self.assertTrue(Path(sh_msg.metadata["overflow_path"]).is_file())
        self.assertLessEqual(count_tokens(sh_msg.content), 120)

        # read_file 按行裁剪并带行号区间提示。
        rf_msg = tools_out["call_rf"]
        self.assertTrue(rf_msg.metadata.get("clipped"))
        self.assertIn("已省略第", rf_msg.content)
        self.assertIn("read_file(path='myagent/demo.py'", rf_msg.content)

        # 再次 recompress 时已打标 clipped 的消息对象保持不变（保护 KV Cache）。
        out2 = c.recompress(out, "检查输出")
        tools_out2 = {m.tool_call_id: m for m in out2 if m.role == "tool"}
        self.assertIs(tools_out2["call_sh"], sh_msg)
        self.assertIs(tools_out2["call_rf"], rf_msg)

    def test_clip_head_tail_default_3_7_keeps_more_tail(self):
        head_part = "H " * 400
        tail_part = "T " * 400
        clipped = clip_head_tail(head_part + tail_part, 200)
        self.assertLessEqual(count_tokens(clipped), 200)
        self.assertGreater(clipped.count("T"), clipped.count("H"))

    def test_record_usage_drives_75_percent_trigger(self):
        llm = self._SummaryLLM("基于真实 usage 触发的摘要")
        c = ContextComposer(
            max_input_tokens=2000,
            max_output_tokens=200,  # input_budget = 1800, 75% = 1350
            llm=llm,
            compact_trigger_ratio=0.75,
            compact_target_ratio=0.30,
        )
        msgs = [
            Message(role="system", content="s"),
            Message(role="user", content="u1"),
            Message(role="assistant", content="a1"),
            Message(role="user", content="u2"),
        ]
        # 本地估算远低于 1350，但服务端上报 prompt_tokens=1400（>= 75%）。
        c.record_usage(prompt_tokens=1400, message_count=len(msgs))
        out = c.recompress(msgs, "u2")
        self.assertEqual(len(llm.calls), 1)
        self.assertTrue(any(SUMMARY_PREFIX in (m.content or "") for m in out))

    def test_count_message_tokens_includes_reasoning_and_tools(self):
        m_plain = Message(role="assistant", content="hi")
        m_reason = Message(
            role="assistant",
            content="hi",
            metadata={"reasoning_content": "很长的思考过程" * 30},
        )
        self.assertGreater(count_message_tokens(m_reason), count_message_tokens(m_plain))
        self.assertGreater(
            count_tools_tokens([{"type": "function", "function": {"name": "a"}}]), 0
        )

    def test_agent_loop_returns_compacted_messages_for_repl_writeback(self):
        # 主循环在触发压缩后，通过 AgentResponse.messages 返回压缩后的上下文。
        summary_llm = self._SummaryLLM("## 用户目标与约束\n- 压缩完成")

        class _MainLLM:
            def __init__(self):
                self.calls = []

            def complete(self, messages, *, tools=None, max_new_tokens=None):
                self.calls.append(list(messages))
                return LLMResponse(text="最终回复", prompt_tokens=1500)

        main_llm = _MainLLM()
        c = ContextComposer(
            max_input_tokens=12000,
            max_output_tokens=1000,  # input_budget = 11000, 75% = 8250
            llm=summary_llm,
            compact_trigger_ratio=0.75,
            compact_target_ratio=0.30,
        )
        params = AgentParams(cwd=str(self.tmp.name), max_turns=3)
        loop = AgentLoop(params, llm=main_llm, composer=c)
        big_history = [
            Message(role="user", content=f"历史{i}" + "文" * 1200)
            for i in range(8)
        ]
        resp = loop.run(AgentRequest(user_input="当前任务", messages=big_history))
        self.assertEqual(resp.stop_reason, StopReason.FINAL_ANSWER)
        self.assertIsNotNone(resp.messages)
        # 返回给 REPL 的工作历史已包含摘要与本轮最终回答，长度远小于原历史。
        self.assertTrue(any(SUMMARY_PREFIX in (m.content or "") for m in resp.messages))
        self.assertLess(len(resp.messages), len(big_history))
        self.assertEqual(resp.messages[-1].role, "assistant")
        self.assertEqual(resp.messages[-1].content, "最终回复")


if __name__ == "__main__":
    unittest.main()
