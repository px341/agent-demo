"""OpenAICompatibleModelClient.complete() 的契约测试。

mock 掉 OpenAI SDK 客户端，验证：
- 消息列表 → chat.completions payload 的映射（system 保留、tool 带 tool_call_id）；
- max_new_tokens / model / max_output_tokens 的参数传递；
- 返回值取 choices[0].message.content。
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from myagent.agent_config import AgentParams, Message
from myagent.agent_loop import AgentLoop
from myagent.contracts import AgentRequest, StopReason
from myagent.provider import DEFAULT_MODEL, OpenAICompatibleModelClient


class FakeCompletions:
    """记录 create() 参数，返回固定内容（可选带 reasoning_content / tool_calls）。"""

    def __init__(
        self,
        content: str = "模型回复",
        reasoning: str | None = None,
        via_model_extra: bool = False,
    ):
        self.content = content
        self.reasoning = reasoning
        self.via_model_extra = via_model_extra
        self.tool_calls = None
        self.usage = None
        self.kwargs: dict | None = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.via_model_extra and self.reasoning is not None:
            # 模拟 SDK 未暴露属性、仅通过 model_extra 携带扩展字段的情况。
            msg = SimpleNamespace(
                content=self.content,
                model_extra={"reasoning_content": self.reasoning},
            )
        else:
            msg = SimpleNamespace(content=self.content)
            if self.reasoning is not None:
                msg.reasoning_content = self.reasoning
        if self.tool_calls is not None:
            msg.tool_calls = self.tool_calls
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=self.usage,
        )


def make_client(
    content: str = "模型回复",
    reasoning: str | None = None,
    via_model_extra: bool = False,
) -> tuple[OpenAICompatibleModelClient, FakeCompletions]:
    fake = FakeCompletions(content, reasoning, via_model_extra)
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    with mock.patch("myagent.provider._get_client", return_value=sdk):
        client = OpenAICompatibleModelClient(AgentParams())
    return client, fake


class ProviderCompleteTest(unittest.TestCase):
    def test_explicit_effort_applies_to_tool_and_summary_calls_only_when_set(self):
        client, fake = make_client()
        messages = [Message(role="user", content="hi")]
        client.complete(messages)
        self.assertNotIn("reasoning_effort", fake.kwargs)
        client.agent_params.reasoning_effort = "low"
        for tools in ([{"type": "function"}], None):
            client.complete(messages, tools=tools)
            self.assertEqual(fake.kwargs["reasoning_effort"], "low")

    def test_message_mapping(self):
        client, fake = make_client()
        messages = [
            Message(role="system", content="系统提示"),
            Message(role="user", content="你好"),
        ]
        client.complete(messages, max_new_tokens=100)

        self.assertEqual(
            fake.kwargs["messages"],
            [
                {"role": "system", "content": "系统提示"},
                {"role": "user", "content": "你好"},
            ],
        )
        self.assertEqual(fake.kwargs["max_tokens"], 100)
        self.assertEqual(fake.kwargs["stream"], False)

    def test_tool_call_pair_passed_through(self):
        """assistant 的 tool_calls 声明与 tool 消息的 tool_call_id 必须原样透传。"""
        client, fake = make_client()
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": '{"path": "a.py"}',
                },
            }
        ]
        messages = [
            Message(
                role="assistant",
                content='{"action": "tool_call", "tool": "read_file", "args": {"path": "a.py"}}',
                tool_calls=tool_calls,
            ),
            Message(role="tool", content="观察结果", tool_call_id="call_1"),
        ]
        client.complete(messages)

        self.assertEqual(
            fake.kwargs["messages"],
            [
                {
                    "role": "assistant",
                    "content": '{"action": "tool_call", "tool": "read_file", "args": {"path": "a.py"}}',
                    "tool_calls": tool_calls,
                },
                {"role": "tool", "content": "观察结果", "tool_call_id": "call_1"},
            ],
        )

    def test_max_new_tokens_falls_back_to_params(self):
        client, fake = make_client()
        client.complete([Message(role="user", content="hi")])

        self.assertEqual(fake.kwargs["max_tokens"], AgentParams().max_output_tokens)

    def test_returns_choices_content(self):
        client, _ = make_client("最终输出")
        resp = client.complete([Message(role="user", content="hi")])
        self.assertEqual(resp.text, "最终输出")

    def test_reasoning_content_extracted(self):
        """thinking mode 的 reasoning_content 应提取进 LLMResponse.metadata。"""
        client, _ = make_client("回答", reasoning="思考过程")
        resp = client.complete([Message(role="user", content="hi")])
        self.assertEqual(resp.text, "回答")
        self.assertEqual(resp.metadata, {"reasoning_content": "思考过程"})

    def test_reasoning_content_via_model_extra(self):
        """SDK 未暴露属性时，应从 model_extra 兜底提取。"""
        client, _ = make_client("回答", reasoning="思考过程", via_model_extra=True)
        resp = client.complete([Message(role="user", content="hi")])
        self.assertEqual(resp.metadata, {"reasoning_content": "思考过程"})

    def test_reasoning_content_passed_back(self):
        """assistant 消息的 reasoning_content 元数据应恢复进请求 payload。"""
        client, fake = make_client()
        messages = [
            Message(
                role="assistant",
                content="输出",
                metadata={"reasoning_content": "上一轮思考"},
            )
        ]
        client.complete(messages)
        self.assertEqual(
            fake.kwargs["messages"][0]["reasoning_content"],
            "上一轮思考",
        )

    def test_no_reasoning_content_omitted(self):
        """无 reasoning_content 时请求 payload 不含该字段。"""
        client, fake = make_client()
        client.complete([Message(role="assistant", content="输出")])
        self.assertNotIn("reasoning_content", fake.kwargs["messages"][0])

    def test_complete_drives_agent_loop(self):
        """complete() 满足 LLMClient Protocol：返回文本即 final 答案。"""
        client, fake = make_client("集成OK")
        loop = AgentLoop(AgentParams(), llm=client)
        resp = loop.run(AgentRequest(user_input="任务"))

        self.assertEqual(resp.stop_reason, StopReason.FINAL_ANSWER)
        self.assertEqual(resp.final_answer, "集成OK")
        self.assertEqual(fake.kwargs["max_tokens"], AgentParams().max_output_tokens)
        # 主循环传入 tools 数组（注册表渲染）。
        self.assertIn("tools", fake.kwargs)

    def test_complete_parses_native_tool_calls(self):
        """complete() 把原生 tool_calls 填进 LLMResponse。"""
        client, fake = make_client("")
        fake.tool_calls = [
            SimpleNamespace(
                id="call_abc",
                type="function",
                function=SimpleNamespace(name="read_file", arguments='{"path": "a.py"}'),
            )
        ]
        resp = client.complete([Message(role="user", content="读")])
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(resp.tool_calls[0]["id"], "call_abc")
        self.assertEqual(resp.tool_calls[0]["function"]["name"], "read_file")

    def test_usage_prompt_tokens_extracted(self):
        """response.usage.prompt_tokens 应提取进 LLMResponse.prompt_tokens。"""
        client, fake = make_client("ok")
        fake.usage = SimpleNamespace(prompt_tokens=4321, completion_tokens=50)
        resp = client.complete([Message(role="user", content="hi")])
        self.assertEqual(resp.prompt_tokens, 4321)

    def test_model_from_env_with_default(self):
        with mock.patch.dict("os.environ", {"DEEPSEEK_MODEL": "my-model"}):
            client, _ = make_client()
        self.assertEqual(client.model, "my-model")

        with mock.patch.dict("os.environ", {"DEEPSEEK_MODEL": ""}):
            client, _ = make_client()
        self.assertEqual(client.model, DEFAULT_MODEL)


if __name__ == "__main__":
    unittest.main()
