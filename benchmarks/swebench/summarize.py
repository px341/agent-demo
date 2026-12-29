"""Verify completed runs offline and export only the first officially resolved patch per task."""
import argparse
import json
from pathlib import Path

if __package__:
    from .run_low import MAX_ATTEMPTS, MODEL, RUNS, digest, write_json
else:
    from run_low import MAX_ATTEMPTS, MODEL, RUNS, digest, write_json


def read(path):
    return json.loads(path.read_bytes())


def verify(slot, task, root):
    key = task["instance_id"]
    seal = read(slot / "generation-summary.json")
    detail, = seal["instances"]
    if (not seal["generation_finished"] or seal["selected_ids"] != [key]
            or detail["instance_id"] != key or seal["model"] != MODEL
            or seal["reasoning_effort"] != "low" or seal["sdk_retries"] != 0):
        raise ValueError(f"Unexpected generation settings in {slot}")
    calls = [json.loads(line) for line in (slot / "usage.jsonl").read_bytes().splitlines()]
    if not calls or len(calls) != seal["model_calls"] or any(
        row["call"] != i or row["reasoning_effort"] != "low"
        or row["model"] != MODEL or row.get("response_model") != MODEL or "error" in row
        for i, row in enumerate(calls, 1)
    ):
        raise ValueError(f"Invalid request log in {slot}")
    code = Path(seal["code"])
    manifest = code / "manifest.json"
    for name, sha in read(manifest).items():
        if digest(code / name) != sha:
            raise ValueError(f"Snapshot mismatch in {code / name}")
    isolation = read(root / f"{key}.isolation.json")[key]
    if (isolation["image_id"] != seal["runtime"] or not isolation["checks"]
            or not all(isolation["checks"].values())):
        raise ValueError(f"Missing isolation for {key}")

    logs = root / "runner/logs/run_evaluation" / slot.name / MODEL / key
    dataset = slot / "dataset.jsonl"
    predictions = slot / "predictions.jsonl"
    prediction = read(predictions)
    patch = slot / "candidate.diff"
    if (read(dataset) != task or digest(dataset) != seal["generation_dataset_sha256"]
            or digest(predictions) != seal["predictions_sha256"]
            or prediction["model_name_or_path"] != MODEL or prediction["instance_id"] != key
            or prediction["model_patch"].encode() != patch.read_bytes()
            or digest(patch) != detail["patch_sha256"] or digest(logs / "patch.diff") != digest(patch)):
        raise ValueError(f"Generation and scoring inputs disagree in {slot}")

    official = read(slot / f"{MODEL}.{slot.name}.json")
    result = read(logs / "report.json")[key]
    if (read(slot / "evaluation-timing.json")["exit_code"] or official["completed_ids"] != [key]
            or result["resolved"] != (key in official["resolved_ids"])
            or (result["resolved"] and (result["infra_failure"] or not result["patch_successfully_applied"]))):
        raise ValueError(f"Incomplete or inconsistent official score for {slot}")
    counts = score_counts(result)
    return {
        "run": slot.name, "resolved": result["resolved"], **counts,
        "turns": detail["turns"], "review_turns": detail["review_turns"],
        "model_calls": len(calls), "stop_reason": detail["stop_reason"],
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "snapshot": str(code.relative_to(root)), "manifest_sha256": digest(manifest),
        "patch_sha256": digest(patch), "report_sha256": digest(logs / "report.json"),
    }


def score_counts(result):
    """Keep unscored attempts in the budget with no invented test counts."""
    if not result.get("tests_status") and not result["resolved"]:
        return {"f2p": None, "p2p": None, "failure": result["infra_failure_reason"]}
    counts = {}
    for category, label in [("FAIL_TO_PASS", "f2p"), ("PASS_TO_PASS", "p2p")]:
        tests = result["tests_status"][category]
        passed = len(tests["success"])
        if result["resolved"] and (not passed or tests["failure"]):
            raise ValueError(f"Missing passing tests for resolved task in {category}")
        counts[label] = f'{passed}/{passed + len(tests["failure"])}'
    return counts


def summarize(root):
    runner = root / "runner"
    dataset = runner / ".swebench-work/data/swebench-verified-mini-test.jsonl"
    manifest = read(dataset.with_suffix(".manifest.json"))
    if digest(dataset) != manifest["sha256"]:
        raise ValueError("Generation dataset checksum mismatch")
    scoring = runner / ".swebench-work/scoring" / dataset.name
    scoring_sha = digest(scoring)
    if scoring_sha != read(scoring.with_suffix(".manifest.json"))["sha256"]:
        raise ValueError("Scoring dataset checksum mismatch")
    tasks = {row["instance_id"]: row for row in map(json.loads, dataset.read_bytes().splitlines())}
    keys = (root / "selected-ids.txt").read_text().splitlines()
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Invalid selection")
    attempts = {}
    for key in keys:
        if set(tasks[key]) != {"instance_id", "repo", "base_commit", "problem_statement"}:
            raise ValueError(f"Unexpected generation fields for {key}")
        slots = sorted((runner / RUNS).glob(f"low-{key}-*"))
        rows = attempts[key] = []
        for n, slot in enumerate(slots, 1):
            if (n > MAX_ATTEMPTS or slot.name != f"low-{key}-{n:02d}"
                    or (rows and rows[-1]["resolved"])):
                raise ValueError(f"Invalid attempt sequence for {key}")
            rows.append(verify(slot, tasks[key], root))
    return {
        "experiment": root.name, "mini_revision": manifest["mini_revision"],
        "dataset_sha256": manifest["sha256"], "scoring_sha256": scoring_sha,
        "model": MODEL, "reasoning_effort": "low",
        "attempt_limit_per_task": MAX_ATTEMPTS,
        "total_attempts": sum(map(len, attempts.values())),
        "total_model_calls": sum(r["model_calls"] for rows in attempts.values() for r in rows),
        "resolved": sum(1 for rows in attempts.values() if rows and rows[-1]["resolved"]),
        "attempts": attempts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, help="Optional new directory for verified results")
    args = parser.parse_args()
    root = args.experiment.resolve()
    summary = summarize(root)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        for key, rows in summary["attempts"].items():
            if rows and rows[-1]["resolved"]:
                patch = root / "runner" / RUNS / rows[-1]["run"] / "candidate.diff"
                (args.output / f"{key}.diff").write_bytes(patch.read_bytes())
        write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
