"""Run a bounded selection, stopping each task after its first official pass."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from .run_low import MAX_ATTEMPTS, MODEL, RUNS
    from .stage import HERE, stage
else:
    from run_low import MAX_ATTEMPTS, MODEL, RUNS
    from stage import HERE, stage


def resolved(runner: Path, key: str) -> bool:
    """A submitted patch or a successful process exit is insufficient."""
    for slot in (runner / RUNS).glob(f"low-{key}-[0-9][0-9]"):
        report = slot / f"{MODEL}.{slot.name}.json"
        if report.exists() and key in json.loads(report.read_bytes())["resolved_ids"]:
            return True
    return False


def run_task(root: Path, code: Path, key: str, attempts: int) -> bool:
    """Serialize generation and scoring for a task, including across invocations."""
    runner = root / "runner"
    with (root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for _ in range(attempts):
            if resolved(runner, key):
                break
            result = subprocess.run(
                [sys.executable, "-B", "-u", str(code / "run_low.py"), key,
                 "--env-file", str(HERE.parents[1] / ".env.llm")],
                cwd=runner,
                check=False,
            )
            if result.returncode:
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("tasks", nargs="+")
    parser.add_argument("--attempts", type=int, default=1)
    args = parser.parse_args()
    root = args.experiment.resolve()
    runner = root / "runner"
    selected = (root / "selected-ids.txt").read_text().splitlines()
    if not set(args.tasks) <= set(selected) or len(args.tasks) != len(set(args.tasks)):
        parser.error("Each task must be unique and belong to the prepared selection")
    if not 1 <= args.attempts <= MAX_ATTEMPTS:
        parser.error("Invalid attempt limit")
    if all(resolved(runner, key) for key in args.tasks):
        print("All selected tasks have already passed. Skipping generation.")
        return
    os.umask(0o077)
    os.environ.setdefault("DOCKER_HOST", f"unix:///run/user/{os.getuid()}/gpuflow/docker.sock")
    os.environ.update(TMPDIR=str(root / "tmp"), HF_HOME=str(root / "tmp/hf"),
                      TIKTOKEN_CACHE_DIR=str(root.parent.parent / "tmp/data-gym-cache"),
                      PYTHONDONTWRITEBYTECODE="1")
    for var in ("DEEPSEEK_MODEL", "DEEPSEEK_API_BASE", "DEEPSEEK_API_KEY"):
        os.environ.pop(var, None)
    code = Path(tempfile.mkdtemp(prefix="snapshot-", dir=root)) / "code"
    stage(runner, code)
    errors = [key for key in args.tasks if not run_task(root, code, key, args.attempts)]
    if errors:
        sys.exit(f"Inspect generation or scoring errors for {errors}")


if __name__ == "__main__":
    main()
