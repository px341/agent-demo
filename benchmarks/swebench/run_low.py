"""One isolated generation with an attempt limit, followed by official scoring.

Run from the prepared Mini runner directory. See README for the staging steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
MAX_ATTEMPTS = 30
MAX_TURNS = 80
OUTPUT = 16384
TIMEOUT = 180
INSTANCE_SECONDS = 1800
MODEL = "kimi-k3.2-flash-eco"
RUNS = Path(".swebench-work/runs")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def reserve(runs: Path, key: str) -> Path:
    """Atomic per-instance slots across processes and code versions, never reused."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
        raise ValueError("Invalid instance ID")
    runs.mkdir(parents=True, exist_ok=True)
    for n in range(1, MAX_ATTEMPTS + 1):
        slot = runs / f"low-{key}-{n:02d}"
        try:
            slot.mkdir()
        except FileExistsError:
            continue
        return slot
    raise RuntimeError(f"{key} has used its {MAX_ATTEMPTS} attempts")


class LowRequests:
    """Audit what reaches the SDK, including compaction requests. No price assumptions."""

    def __init__(self, sdk, key, runs, bounded_request):
        self.sdk = sdk.with_options(max_retries=0, timeout=TIMEOUT)
        self.key = key
        self.runs = runs
        self.bounded_request = bounded_request
        self.slot = None
        self.calls = 0
        self.failed = False
        self.deadline = time.monotonic() + INSTANCE_SECONDS

    def create(self, **kwargs):
        if (self.failed or kwargs.get("model") != MODEL or kwargs.get("reasoning_effort") != "low"
                or kwargs.get("extra_body")):
            raise RuntimeError("Low-only request policy rejected the request")
        seconds = min(TIMEOUT, self.deadline - time.monotonic())
        if seconds <= 0:
            raise TimeoutError("Task deadline reached")
        if self.slot is None:
            self.slot = reserve(self.runs, self.key)
            print(now(), "Start", self.slot, flush=True)
        self.calls += 1
        row = {"at": now(), "call": self.calls, "model": kwargs["model"],
               "reasoning_effort": kwargs["reasoning_effort"], "tools": bool(kwargs.get("tools"))}
        kwargs["timeout"] = seconds
        start = time.monotonic()
        try:
            reply = self.bounded_request(self, kwargs, seconds)
            choice = reply.choices[0]
            row.update(finish_reason=choice.finish_reason, response_model=reply.model,
                       actions=[c.function.name for c in choice.message.tool_calls or []])
            if reply.usage is not None:
                row.update(prompt_tokens=reply.usage.prompt_tokens,
                           completion_tokens=reply.usage.completion_tokens)
            return reply
        except Exception as exc:  # noqa: BLE001 - redact SDK details before returning to the agent
            self.failed = True
            row.update(error=type(exc).__name__, status=getattr(exc, "status_code", None))
            raise RuntimeError(f"Model request failed ({row['error']}, HTTP {row['status']})") from None
        finally:
            row["seconds"] = round(time.monotonic() - start, 2)
            with (self.slot / "usage.jsonl").open("a", encoding="utf-8") as out:
                print(json.dumps(row), file=out)


def generate(key, env_file):
    from dotenv import dotenv_values

    from myagent import swebench_mini as batch
    from myagent.agent_config import AgentParams
    from myagent.provider import OpenAICompatibleModelClient

    rows = batch.checked_records(batch.DEFAULT_DATASET)
    task, = batch.select_records(rows, [key], 1)
    spec = batch.load_environments(batch.DEFAULT_ENVIRONMENTS)[key]
    if spec["base_commit"] != task["base_commit"]:
        raise ValueError("Wrong base commit")
    acceptance = json.loads(Path("..", key + ".isolation.json").read_text())[key]
    if acceptance["image_id"] != spec["image_id"] or not all(acceptance["checks"].values()):
        raise ValueError("Missing isolation checks for this image")
    config = dotenv_values(env_file)
    url = urlsplit(config.get("DEEPSEEK_API_BASE") or "")
    if (config.get("DEEPSEEK_MODEL") != MODEL or not config.get("DEEPSEEK_API_KEY")
            or url.scheme != "https" or not url.hostname or url.username or url.password):
        raise ValueError("Expected the configured Kimi model and an HTTPS endpoint")
    for name in ("DEEPSEEK_MODEL", "DEEPSEEK_API_KEY", "DEEPSEEK_API_BASE"):
        os.environ[name] = config[name]
    llm = OpenAICompatibleModelClient(AgentParams(max_output_tokens=OUTPUT, reasoning_effort="low"))
    requests = LowRequests(llm.client, key, RUNS, batch.BudgetedClient._bounded_request)
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=requests))
    start = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="mini-checkout-") as temp:
            checkout = batch.prepare_checkout(task, Path(temp))
            prediction, response = batch.run_instance(
                task, checkout, llm, environment=spec, max_turns=MAX_TURNS,
                max_output_tokens=OUTPUT, instance_seconds=INSTANCE_SECONDS,
                system_prompt=(HERE / "repair.md").read_text(encoding="utf-8"),
                review_prompt=(HERE / "review.md").read_text(encoding="utf-8"),
            )
    finally:
        requests.sdk.close()
        for name in ("DEEPSEEK_MODEL", "DEEPSEEK_API_KEY", "DEEPSEEK_API_BASE"):
            os.environ.pop(name, None)
    slot = requests.slot
    if not slot:
        raise RuntimeError("No model request made")
    patch = prediction["model_patch"]
    (slot / "candidate.diff").write_bytes(patch.encode())
    for name, row in [("dataset.jsonl", task), ("predictions.jsonl", prediction)]:
        (slot / name).write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    steps = [asdict(step) for step in response.steps]
    for step in steps:
        step.pop("assistant_metadata", None)
    write_json(slot / "trajectory.json", steps)
    detail = {"instance_id": key, "patch_sha256": digest(slot / "candidate.diff"),
              "patch_chars": len(patch), "stop_reason": response.stop_reason.value,
              "turns": response.turns_used, "tool_calls": response.tool_calls,
              "review_turns": [s["turn"] for s in steps if s["review_prompt"]], "error": response.error}
    write_json(slot / "generation-summary.json", {
        "model": MODEL, "reasoning_effort": "low", "sdk_retries": 0, "model_calls": requests.calls,
        "selected_ids": [key], "instances": [detail], "generation_finished": True,
        "finished_at": now(), "seconds": round(time.monotonic() - start, 2),
        "max_turns": MAX_TURNS, "runtime": spec["image_id"], "code": str(HERE),
        "generation_dataset_sha256": digest(slot / "dataset.jsonl"),
        "predictions_sha256": digest(slot / "predictions.jsonl"),
    })
    batch.verify_seal(slot)
    print(now(), slot.name, json.dumps(detail), flush=True)
    return slot, bool(patch)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance_id")
    parser.add_argument("--env-file", type=Path, required=True)
    args = parser.parse_args()
    if args.instance_id not in Path("../selected-ids.txt").read_text().splitlines():
        parser.error("Instance is outside this batch")
    slot, delivered = generate(args.instance_id, args.env_file)
    if not delivered:
        return 2
    # The original runner loads private evaluation records only in this process.
    return subprocess.call([sys.executable, "-B", "-m", "myagent.swebench_mini",
                            "eval", "--run-id", slot.name])


if __name__ == "__main__":
    raise SystemExit(main())
