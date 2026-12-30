"""MemoryManager：会话存档、水位线状态机、摘要聚合与注入文本。

对齐 oh-my-pi 精简版记忆设计：

- 会话原文逐条追加 ``memories/<sessionId>.jsonl``（脱敏后）；
- 退出只打 ``status="closed"``（零 LLM 成本），下次启动 :meth:`sweep`
  统一扫描：closed 会话按内容水位线（``archive_mtime`` vs mtime）判断是否
  需要重新汇总，failed 会话在 retry 上限内重试，open 会话按 mtime 静止阈值
  兜底进程被杀的场景；
- 幂等：``.state/<sessionId>.json`` 记录 ``archive_mtime`` 水位线，
  内容没变（mtime 相同且 status=done）不重提，不重复花 LLM 钱；
- 可重试：LLM 失败记 ``status=failed, retry+1``，下次启动重试，超过
  ``max_retry``（默认 3 次）放弃并标记 ``failed_done``；
- 最近 3 份会话摘要直接注入。只有移出窗口的内容才并入长期记忆，
  提取时间变化不会把旧会话提升到最近窗口。

``MemoryManager`` 可无 LLM 构造（``llm=None``），此时仅作为存档器：
``append_message`` / ``close_session`` 正常，``sweep`` 无副作用。
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from ..agent_config import Message
from ..contracts import LLMClient
from .archive import append_archive, archive_path, read_archive
from .summarizer import SummarizeError, Summarizer

#: 状态值。
STATUS_OPEN = "open"          # 会话进行中（追加消息时的初始状态）
STATUS_CLOSED = "closed"      # 会话已正常退出，待汇总
STATUS_DONE = "done"          # 已成功汇总（幂等跳过）
STATUS_FAILED = "failed"      # 汇总失败，待重试
STATUS_FAILED_DONE = "failed_done"  # 重试次数耗尽，放弃

#: open 会话被判定为「已结束」的 mtime 静止阈值（秒）。
DEFAULT_IDLE_THRESHOLD = 60

#: 单会话汇总失败允许的重试次数。
DEFAULT_MAX_RETRY = 3

#: 注入 system prompt 的跨会话记忆截断字符数。
DEFAULT_MAX_CONTEXT_CHARS = 4000

#: 聚合 manifest 文件名。
AGGREGATE_MANIFEST = "aggregate.json"
RECENT_SESSIONS = 3
MANIFEST_VERSION = 2


def new_session_id(now: datetime | None = None) -> str:
    """生成会话 ID：session_YYYYMMDD_HHMMSS_<4 位随机>。"""
    now = now or datetime.now()
    return f"session_{now:%Y%m%d_%H%M%S}_{secrets.token_hex(2)}"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    """先写同目录临时文件，防止进程中断时留下半份摘要或状态。"""
    f = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    tmp = Path(f.name)
    try:
        with f:
            f.write(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _fit_sections(sections: list[str], limit: int) -> str:
    """短段原样保留，剩余字符在长段之间平分，避免任一会话挤掉其他记忆。"""
    marker = "…（已截断）"
    remaining = max(0, limit - 2 * (len(sections) - 1))
    parts = sections.copy()
    for count, i in enumerate(sorted(range(len(parts)), key=lambda i: len(parts[i]))):
        quota = remaining // (len(parts) - count)
        if len(parts[i]) > quota:
            parts[i] = parts[i][:max(0, quota - len(marker))] + marker[:quota]
        remaining -= len(parts[i])
    return "\n\n".join(parts)[:limit]


class MemoryManager:
    """会话记忆管理器：实现 contracts.MemoryStore 协议。"""

    def __init__(
        self,
        memory_dir: str | Path,
        llm: LLMClient | None = None,
        prompts_dir: str | Path | None = None,
        session_id: str | None = None,
        idle_threshold: float = DEFAULT_IDLE_THRESHOLD,
        max_retry: int = DEFAULT_MAX_RETRY,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    ):
        self.memory_dir = Path(memory_dir).resolve()
        self.state_dir = self.memory_dir / ".state"
        self.llm = llm
        self.session_id = session_id or new_session_id()
        self.idle_threshold = idle_threshold
        self.max_retry = max_retry
        self.max_context_chars = max_context_chars

        if llm is not None:
            from ..agent_config import PROMPT_DIR

            self.summarizer = Summarizer(
                llm, prompts_dir or PROMPT_DIR
            )
        else:
            self.summarizer = None

        self.state_dir.mkdir(parents=True, exist_ok=True)

    # ---- 存档（会话生命周期，由 REPL 层调用） ----

    def append_message(self, message: Message) -> None:
        """把一条会话消息脱敏后追加进本次会话 JSONL 存档。"""
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        append_archive(self.memory_dir, self.session_id, message)
        self._save_state(self.session_id, {"status": STATUS_OPEN})

    def close_session(self) -> None:
        """标记本次会话「可汇总」；不触发 LLM 调用。"""
        if not archive_path(self.memory_dir, self.session_id).is_file():
            return
        state = self._load_state(self.session_id)
        state["status"] = STATUS_CLOSED
        self._save_state(self.session_id, state)

    # ---- 注入（主循环读取） ----

    def _window(self) -> tuple[list[Path], list[Path]]:
        # 会话名含创建时间。重新提取摘要会改变 mtime，不能据此调整先后顺序。
        paths = sorted(self.memory_dir.glob("*.summary.md"), key=lambda p: p.name)
        return paths[:-RECENT_SESSIONS], paths[-RECENT_SESSIONS:]

    def context_block(self, max_chars: int | None = None) -> str:
        """优先展示最近三次独立摘要，再附加已确认只覆盖较早会话的长期摘要。"""
        limit = self.max_context_chars if max_chars is None else max_chars
        if limit <= 0:
            return ""
        older, recent = self._window()
        sections: list[str] = []
        for path in reversed(recent):
            try:
                text = path.read_text(encoding="utf-8").strip()
            except OSError:
                continue
            if text:
                session_id = path.name.removesuffix(".summary.md")
                # 提取器写出的标题含同一个 ID，注入时只展示一次。
                body = text.removeprefix(f"# 会话摘要 {session_id}\n").lstrip()
                sections.append(f"### 近期会话 {session_id}\n{body}")

        manifest = self._load_manifest()
        summary = self._read_aggregate()
        # 兼容仅提供 summary.md 的调用方。旧版全量聚合可能包含近期会话，
        # 有单会话摘要时必须确认覆盖范围，避免迁移失败时重复注入。
        if not recent and not manifest:
            if not summary:
                return ""
            return "## 跨会话记忆\n\n" + _fit_sections([summary], limit)
        if self._valid_prefix(older, manifest, summary):
            sections.append(f"### 更早会话汇总\n{summary}")
        if not sections:
            return ""
        # 嵌套摘要中的一级、二级标题不应提前结束 ContextComposer 的记忆段。
        sections = [re.sub(r"^#{1,2} ", "#### ", x, flags=re.M) for x in sections]
        body = _fit_sections(sections, limit)
        return f"## 跨会话记忆\n\n{body}"

    # ---- 汇总（下次启动，由调用方触发） ----

    def sweep(self) -> None:
        """提取有变化的会话，再将移出近期窗口的摘要增量并入 summary.md。

        无 LLM 注入时直接返回（仅存档用途）；出错均不抛出，状态记入
        .state 供下次重试。
        """
        if self.llm is None or self.summarizer is None:
            return
        if not self.memory_dir.is_dir():
            return

        for session_file in sorted(self.memory_dir.glob("session_*.jsonl")):
            session_id = session_file.stem
            if not self._should_process(session_id, session_file):
                continue
            self._process_session(session_id)

        self._maybe_aggregate()

    def _should_process(self, session_id: str, session_file: Path) -> bool:
        """按状态与 mtime 水位线决定本次是否需要处理该会话。"""
        state = self._load_state(session_id)
        status = state.get("status")
        mtime = session_file.stat().st_mtime

        if status == STATUS_DONE:
            # 幂等：内容没变（mtime 与上次处理时一致）→ 跳过。
            return state.get("archive_mtime") != mtime
        if status == STATUS_FAILED_DONE:
            return False  # 已放弃
        if status == STATUS_FAILED:
            if state.get("retry", 0) < self.max_retry:
                return True
            # 重试次数耗尽：标记放弃，避免下次再次进入判定。
            self._save_state(
                session_id,
                {"status": STATUS_FAILED_DONE, "retry": state.get("retry", 0)},
            )
            return False
        if status == STATUS_CLOSED:
            # 内容驱动：仅当从未汇总过或存档有新增（mtime 变化）才重新处理。
            # 不能「closed 无条件处理」——否则重新进入一个已结束的会话，
            # 即使一句话没说（JSONL 内容未变），每次退出后 sweep 都会
            # 重复调用 LLM 做 extract（会话可恢复场景的重复计费）。
            return state.get("archive_mtime") != mtime
        # open 或无状态：mtime 静止超阈值才兜底处理（进程被杀场景）。
        if state.get("archive_mtime") is not None:
            return False
        return (datetime.now().timestamp() - mtime) >= self.idle_threshold

    def _process_session(self, session_id: str) -> None:
        """提取单个会话的独立摘要并记录处理状态。"""
        state = self._load_state(session_id)
        session_file = archive_path(self.memory_dir, session_id)
        mtime = session_file.stat().st_mtime
        records = read_archive(self.memory_dir, session_id)
        if not records:
            # 空存档：没有可汇总内容，直接标记 done 避免反复扫描。
            self._save_state(
                session_id, {"status": STATUS_DONE, "archive_mtime": mtime}
            )
            return

        try:
            assert self.summarizer is not None
            summary_md = self.summarizer.extract(session_id, records)
        except SummarizeError as exc:
            retry = state.get("retry", 0) + 1
            self._save_state(
                session_id,
                {
                    "status": STATUS_FAILED,
                    "retry": retry,
                    "archive_mtime": mtime,
                    "last_error": str(exc),
                },
            )
            return

        _atomic_write(self.memory_dir / f"{session_id}.summary.md", summary_md)
        self._save_state(
            session_id,
            {"status": STATUS_DONE, "archive_mtime": mtime, "retry": 0},
        )

    def _read_aggregate(self) -> str:
        try:
            return (self.memory_dir / "summary.md").read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    @staticmethod
    def _valid_prefix(older: list[Path], manifest: dict, summary: str) -> bool:
        """上次成功合并的历史必须仍为本次历史的前缀，且摘要与进度相符。"""
        sources = manifest.get("sources")
        if (
            manifest.get("version") != MANIFEST_VERSION
            or not summary
            or not isinstance(sources, dict)
            or not sources
            or any(not isinstance(v, dict) or not {"stamp", "sha"} <= v.keys()
                   for v in sources.values())
            or manifest.get("summary_sha") != _sha256(summary)
        ):
            return False
        return sorted(sources) == [p.name for p in older[:len(sources)]]

    def _maybe_aggregate(self) -> None:
        """正常只合并新增前缀。旧版迁移、已合并历史变化或进度失配时从独立摘要重建。"""
        older, _ = self._window()
        manifest = self._load_manifest()
        output = self.memory_dir / "summary.md"
        if not older:
            # 旧版总摘要可能涵盖全部近期会话。保留原文件，但不再注入或用作增量基底。
            if manifest and manifest.get("sources") != {}:
                self._save_manifest({"version": MANIFEST_VERSION, "sources": {}})
            return

        previous = self._read_aggregate()
        prior = manifest.get("sources", {})
        if not self._valid_prefix(older, manifest, previous):
            prior = {}
            previous = ""

        # 通常只检查已合并文件的大小和时间。文件改写后再比较文本摘要，
        # 避免仅触碰时间戳就重算长期记忆。
        sources = {}
        pending = []
        rebuild = False
        for path in older:
            stat = path.stat()
            stamp = [stat.st_mtime_ns, stat.st_size]
            old = prior.get(path.name)
            if old and old["stamp"] == stamp:
                sources[path.name] = old
                continue
            text = path.read_text(encoding="utf-8")
            digest = _sha256(text)
            sources[path.name] = {"stamp": stamp, "sha": digest}
            if old is None:
                pending.append(text)
            elif old["sha"] != digest:
                rebuild = True

        if rebuild:
            previous = ""
            pending = [p.read_text(encoding="utf-8") for p in older]
        if pending:
            try:
                assert self.summarizer is not None
                previous = self.summarizer.aggregate(pending, previous=previous)
            except SummarizeError as exc:
                # 不推进进度。下次重试时仍然从上次成功的摘要和同一批输入开始。
                self._save_manifest({**manifest, "aggregate_error": str(exc)})
                return
            _atomic_write(output, previous)
        updated = {
            "version": MANIFEST_VERSION,
            "sources": sources,
            "summary_sha": _sha256(previous),
        }
        if updated != manifest:
            self._save_manifest(updated)

    # ---- .state 读写 ----

    def _state_path(self, session_id: str) -> Path:
        return self.state_dir / f"{session_id}.json"

    def _load_state(self, session_id: str) -> dict[str, Any]:
        path = self._state_path(session_id)
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_state(self, session_id: str, state: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self._state_path(session_id)
        _atomic_write(path, json.dumps(state, ensure_ascii=False, indent=2))

    def _manifest_path(self) -> Path:
        return self.state_dir / AGGREGATE_MANIFEST

    def _load_manifest(self) -> dict[str, Any]:
        path = self._manifest_path()
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write(
            self._manifest_path(), json.dumps(manifest, ensure_ascii=False, indent=2)
        )
