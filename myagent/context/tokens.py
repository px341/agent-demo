"""token 计数与裁剪：tiktoken cl100k_base 惰性加载（离线可用）。

计数方式：
- ``count_message_tokens``：统计 role / content / tool_calls / tool_call_id /
  reasoning_content，接近真实请求 token 消耗；
- ``count_tools_tokens``：统计 OpenAI tools schema 占用的固定 token（带缓存）。

裁剪方式：
- ``truncate_to_tokens``：保留开头、截断尾部（system / memory 裁剪用）；
- ``clip_head_tail``：按比例（默认 3:7）保留开头与结尾，中间省略并可附回查提示；
- ``clip_read_file_output``：针对 ``read_file`` 输出按行边界 3:7 裁剪并标明省略行号；
- ``clip_diff_hunks``：针对 unified diff 按 ``@@`` hunk 边界对齐裁剪。
"""
from __future__ import annotations

import json
import re
from typing import Any

try:
    import tiktoken  # type: ignore
except ImportError:  # pragma: no cover - 离线或未安装 tiktoken 时走内置近似编码器
    tiktoken = None

#: 编码器缓存（懒加载）。
_encoding = None

#: 降级近似切分正则（无 tiktoken 或离线无 BPE 缓存时使用）：
#: 英文单词/数字（每 4 字符约 1 token）、单个非 ASCII 字符、空白、单标点。
_FALLBACK_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{1,4}|[^\x00-\x7f]|\s+|.")


class _FallbackEncoding:
    """tiktoken 不可用时的纯 Python 近似编码器，保持 encode/decode 无损接口。"""

    def encode(self, text: str) -> list[str]:
        return _FALLBACK_TOKEN_RE.findall(text)

    def decode(self, tokens: list[str]) -> str:
        return "".join(tokens)


#: tools schema token 计数缓存（按序列化字符串缓存，避免每轮重复编码）。
_tools_token_cache: dict[str, int] = {}

#: ``read_file`` 输出首行格式：``path（第 start-end 行，共 total 行）：``
_READ_FILE_HEADER_RE = re.compile(
    r"^(?P<path>.+?)（第 (?P<start>\d+)-(?P<end>\d+) 行，共 (?P<total>\d+) 行）：\n(?P<body>.*)$",
    re.DOTALL,
)


def _get_encoding():
    """获取 cl100k_base 编码器（首次调用时懒加载并缓存；不可用时降级近似编码器）。"""
    global _encoding
    if _encoding is None:
        if tiktoken is not None:
            try:
                _encoding = tiktoken.get_encoding("cl100k_base")
            except Exception:
                _encoding = _FallbackEncoding()
        else:
            _encoding = _FallbackEncoding()
    return _encoding


def count_tokens(text: str | None) -> int:
    """统计一段文本的 token 数；None / 空串为 0。"""
    if not text:
        return 0
    return len(_get_encoding().encode(text))


def count_message_tokens(message) -> int:
    """统计一条消息的 token 数（role + content + tool_calls + tool_call_id + reasoning）。"""
    total = count_tokens(message.role)
    total += count_tokens(message.content)
    if message.tool_calls:
        total += count_tokens(json.dumps(message.tool_calls, ensure_ascii=False))
    total += count_tokens(message.tool_call_id)
    metadata = getattr(message, "metadata", None) or {}
    reasoning = metadata.get("reasoning_content")
    if reasoning:
        total += count_tokens(str(reasoning))
    return total


def count_tools_tokens(tools: list[dict[str, Any]] | None) -> int:
    """统计 OpenAI tools schema 占用的 token 数（相同定义走缓存）。"""
    if not tools:
        return 0
    serialized = json.dumps(tools, ensure_ascii=False, sort_keys=True)
    cached = _tools_token_cache.get(serialized)
    if cached is not None:
        return cached
    tokens = count_tokens(serialized)
    # 防止动态 tools 场景无限膨胀缓存。
    if len(_tools_token_cache) >= 16:
        _tools_token_cache.clear()
    _tools_token_cache[serialized] = tokens
    return tokens


def truncate_to_tokens(text: str, budget: int) -> str:
    """按 token 预算截断文本尾部；超出时保留开头 + 裁剪标记。"""
    if budget <= 0:
        return ""
    tokens = _get_encoding().encode(text)
    if len(tokens) <= budget:
        return text
    return _get_encoding().decode(tokens[:budget]) + "\n…[已裁剪]"


def clip_head_tail(
    text: str,
    budget: int,
    *,
    head_ratio: float = 0.3,
    hint: str | None = None,
) -> str:
    """按 token 预算裁剪文本为开头 + 结尾（默认 3:7），中间省略并加标记。

    报错堆栈、测试总结、编译最终错误大多出现在输出尾部，因此默认保留
    30% 开头 + 70% 结尾，信息密度高于 5:5 对半切分。保留的均为原文片段。
    """
    if budget <= 0:
        return ""
    encoding = _get_encoding()
    tokens = encoding.encode(text)
    if len(tokens) <= budget:
        return text

    ratio = min(0.9, max(0.1, head_ratio))
    extra = f"；{hint}" if hint else ""
    marker = f"\n…[已裁剪：原 {len(tokens)} token{extra}]…\n"
    marker_tokens = len(encoding.encode(marker))
    content_budget = budget - marker_tokens

    if content_budget < 2:
        # 预算极小时仍尽量保留首尾至少 1 token 与简化标记，避免彻底丢弃端点。
        short_marker = "\n…[已裁剪]…\n"
        short_budget = max(2, budget - len(encoding.encode(short_marker)))
        head_len = max(1, int(short_budget * ratio))
        tail_len = max(1, short_budget - head_len)
        head = encoding.decode(tokens[:head_len])
        tail = encoding.decode(tokens[-tail_len:])
        return head + short_marker + tail

    head_len = max(1, int(content_budget * ratio))
    tail_len = max(1, content_budget - head_len)
    if head_len + tail_len > content_budget:
        head_len = max(1, content_budget - tail_len)
    head = encoding.decode(tokens[:head_len])
    tail = encoding.decode(tokens[-tail_len:])
    return head + marker + tail


def clip_read_file_output(
    text: str,
    budget: int,
    *,
    head_ratio: float = 0.3,
    overflow_path: str | None = None,
) -> str:
    """针对 ``read_file`` 输出按行边界 3:7 裁剪，并标注省略行号以便精确补读。"""
    if budget <= 0:
        return ""
    encoding = _get_encoding()
    total_tokens = len(encoding.encode(text))
    if total_tokens <= budget:
        return text

    match = _READ_FILE_HEADER_RE.match(text)
    if not match:
        hint = f"完整输出已保存至 {overflow_path}" if overflow_path else None
        return clip_head_tail(text, budget, head_ratio=head_ratio, hint=hint)

    file_path = match.group("path")
    start_line = int(match.group("start"))
    end_line = int(match.group("end"))
    total_lines = int(match.group("total"))
    body = match.group("body")
    lines = body.split("\n")
    if len(lines) <= 2:
        hint = (
            f"可用 read_file(path={file_path!r}, start_line=..., end_line=...) 分段读取"
        )
        if overflow_path:
            hint += f"；完整输出：{overflow_path}"
        return clip_head_tail(text, budget, head_ratio=head_ratio, hint=hint)

    header = f"{file_path}（第 {start_line}-{end_line} 行，共 {total_lines} 行）："
    header_tokens = len(encoding.encode(header + "\n"))
    sample_hint = (
        f"已省略第 {start_line}-{end_line} 行，"
        f"可用 read_file(path={file_path!r}, start_line={start_line}, end_line={end_line}) 查看"
    )
    if overflow_path:
        sample_hint += f"；完整输出：{overflow_path}"
    marker_reserve = len(
        encoding.encode(f"\n…[已裁剪：原 {total_tokens} token；{sample_hint}]…\n")
    )
    content_budget = budget - header_tokens - marker_reserve
    if content_budget <= 10:
        return clip_head_tail(
            text,
            budget,
            head_ratio=head_ratio,
            hint=f"完整输出：{overflow_path}" if overflow_path else None,
        )

    ratio = min(0.9, max(0.1, head_ratio))
    head_budget = max(1, int(content_budget * ratio))
    tail_budget = max(1, content_budget - head_budget)

    line_tokens = [len(encoding.encode(line)) + 1 for line in lines]

    head_count = 0
    used_head = 0
    for t in line_tokens:
        if used_head + t > head_budget:
            break
        used_head += t
        head_count += 1

    tail_count = 0
    used_tail = 0
    for idx in range(len(lines) - 1, head_count - 1, -1):
        t = line_tokens[idx]
        if used_tail + t > tail_budget:
            break
        used_tail += t
        tail_count += 1

    # 若单行过长导致头尾都没放进整行，退化到 token 级头尾裁剪。
    if head_count == 0 and tail_count == 0:
        return clip_head_tail(
            text,
            budget,
            head_ratio=head_ratio,
            hint=f"完整输出：{overflow_path}" if overflow_path else None,
        )

    if head_count + tail_count >= len(lines):
        return text

    omitted_start = start_line + head_count
    omitted_end = start_line + len(lines) - tail_count - 1
    hint = (
        f"已省略第 {omitted_start}-{omitted_end} 行，"
        f"可用 read_file(path={file_path!r}, start_line={omitted_start}, end_line={omitted_end}) 查看"
    )
    if overflow_path:
        hint += f"；完整输出：{overflow_path}"
    marker = f"…[已裁剪：原 {total_tokens} token；{hint}]…"

    parts = [header]
    if head_count > 0:
        parts.append("\n".join(lines[:head_count]))
    parts.append(marker)
    if tail_count > 0:
        parts.append("\n".join(lines[-tail_count:]))
    return "\n".join(parts)


#: unified diff hunk 起始行的正则（``@@ -12,7 +12,8 @@ ...``）。
_HUNK_RE = re.compile(r"^@@[ \t]")


def clip_diff_hunks(text: str, budget: int) -> str:
    """按 token 预算裁剪 unified diff，保留**完整的 hunk**（不切 hunk 中间）。

    git diff 的输出若用头尾 token 裁剪，会从 hunk 中间切开、把 ``@@`` 头
    变成孤儿，模型看到的是一块拼不起来的碎片。本函数按 ``@@`` hunk 边界
    裁剪：文件头全部保留，hunk 从前往后尽量多保留，再从后往前补保留，
    中间被裁剪的 hunk 用 ``…[已裁剪 N 个 hunk]…`` 标记。

    保留的都是原文字符串，不改写内容。
    """
    if budget <= 0:
        return ""
    encoding = _get_encoding()
    if len(encoding.encode(text)) <= budget:
        return text

    lines = text.split("\n")
    # 切分为块：header（文件头/无 hunk 内容）与 hunk（@@ 起始）。
    blocks: list[tuple[str, list[str]]] = []
    current: list[str] = []
    kind = "header"

    def flush() -> None:
        nonlocal current
        if current:
            blocks.append((kind, current))
            current = []

    for line in lines:
        if line.startswith("diff --git"):
            flush()
            current = [line]
            kind = "header"
        elif _HUNK_RE.match(line):
            flush()
            current = [line]
            kind = "hunk"
        else:
            current.append(line)
    flush()

    header_lines: list[str] = []
    hunks: list[list[str]] = []
    for block_kind, block_lines in blocks:
        if block_kind == "header":
            header_lines.extend(block_lines)
        else:
            hunks.append(block_lines)

    if not hunks:
        # 纯 stat 或非 hunk 内容：退化为头尾裁剪。
        return clip_head_tail(text, budget)

    header_tokens = len(encoding.encode("\n".join(header_lines)))
    budget_left = budget - header_tokens
    if budget_left <= 0:
        return clip_head_tail(text, budget)

    hunk_tokens = [len(encoding.encode("\n".join(h))) for h in hunks]
    kept = [False] * len(hunks)
    used = 0
    for i, t in enumerate(hunk_tokens):
        if used + t <= budget_left:
            kept[i] = True
            used += t
    for i in range(len(hunks) - 1, -1, -1):
        if kept[i]:
            continue
        if used + hunk_tokens[i] <= budget_left:
            kept[i] = True
            used += hunk_tokens[i]

    kept_count = sum(kept)
    skipped_total = len(hunks) - kept_count
    if skipped_total == 0:
        return text  # 预算实际够（token 计数误差回退）

    out = list(header_lines)
    prev_kept_idx = -1
    marker_emitted = False
    for i, (h, is_kept) in enumerate(zip(hunks, kept)):
        if not is_kept:
            continue
        if prev_kept_idx == -1 and i > 0:
            out.append(f"\n…[已裁剪 {i} 个 hunk，保留 {kept_count}/{len(hunks)}]…\n")
            marker_emitted = True
        elif prev_kept_idx >= 0 and i - prev_kept_idx > 1:
            out.append(f"\n…[已裁剪 {i - prev_kept_idx - 1} 个 hunk]…\n")
            marker_emitted = True
        out.extend(h)
        prev_kept_idx = i
    if not marker_emitted and skipped_total:
        out.append(f"\n…[已裁剪 {skipped_total} 个 hunk]…")
    return "\n".join(out)
