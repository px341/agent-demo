"""Snapshot the current agent and only the six archived Mini adapter modules."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULES = ("swebench", "swebench_mini", "swebench_eval",
           "benchmark_checks", "benchmark_container", "sandbox_runner")


def stage(runner: Path, target: Path):
    target = target.resolve()
    target.mkdir(parents=True, exist_ok=False)
    shutil.copytree(HERE.parents[1] / "myagent", target / "myagent",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env*"))
    for name in MODULES:
        source = runner / "myagent" / (name + ".py")
        shutil.copyfile(source, target / "myagent" / source.name)
    for name in ("run_low.py", "repair.md", "review.md"):
        shutil.copyfile(HERE / name, target / name)
    subprocess.run(["git", "apply", str(HERE / "adapter.patch")], cwd=target, check=True)
    manifest = {str(p.relative_to(target)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(target.rglob("*")) if p.is_file()}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Staged {len(manifest)} files in {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.runner, args.destination)
