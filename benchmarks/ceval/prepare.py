"""Prepare pinned local C-Eval data with the harness's standard prompts."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import lm_eval
import pyarrow.parquet as pq
import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
REVISION = "617524a00b307ff6f9933702f724131fe12ca7ce"
SNAPSHOT = Path("/var/tmp/wangpan-local-llm/huggingface/hub/datasets--ceval--ceval-exam/snapshots") / REVISION
MODEL = Path("/var/tmp/wangpan-local-llm/models/Qwen3-8B")
TASKS = ROOT / "tasks"
TASKS.mkdir(parents=True, exist_ok=True)
source = Path(lm_eval.__file__).parent / "tasks/ceval"
base = yaml.safe_load((source / "_default_ceval_yaml").read_text())
base["dataset_path"] = "parquet"
(TASKS / "base_ceval.yaml").write_text(yaml.safe_dump(base, allow_unicode=True, sort_keys=False))
group = yaml.safe_load((source / "_ceval-valid.yaml").read_text())
group["group"] = "ceval_local_validation"
group["task"] = []
subjects = []
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
max_prompt_tokens = 0

def question(row):
    return row["question"].strip() + "\n" + "\n".join(f"{letter}. {row[letter]}" for letter in "ABCD") + "\n答案："

for path in sorted(source.glob("ceval-valid_*.yaml")):
    config = yaml.safe_load(path.read_text())
    subject = config["dataset_name"]
    dev_path = SNAPSHOT / subject / "dev-00000-of-00001.parquet"
    val_path = SNAPSHOT / subject / "val-00000-of-00001.parquet"
    dev = pq.read_table(dev_path).to_pylist()
    val = pq.read_table(val_path).to_pylist()
    assert len(dev) == 5
    assert all(row["answer"] in "ABCD" for row in dev + val)
    prefix = config["description"] + "\n\n".join(question(row) + " " + row["answer"] for row in dev) + "\n\n"
    lengths = [len(ids) for ids in tokenizer([prefix + question(row) for row in val], add_special_tokens=False)["input_ids"]]
    max_prompt_tokens = max(max_prompt_tokens, max(lengths))
    config.update({
        "task": f"ceval_local_{subject}", "include": "base_ceval.yaml",
        "dataset_name": None,
        "dataset_kwargs": {"data_files": {"dev": str(dev_path), "val": str(val_path)}},
    })
    (TASKS / f"ceval_local_{subject}.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    group["task"].append(config["task"])
    subjects.append({
        "subject": subject, "task": config["task"], "questions": len(val),
        "dev_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
    })

assert len(subjects) == 52
assert sum(s["questions"] for s in subjects) == 1346
assert max_prompt_tokens < 8192, max_prompt_tokens
(TASKS / "group_ceval.yaml").write_text(yaml.safe_dump(group, allow_unicode=True, sort_keys=False))
manifest = {
    "benchmark": "C-Eval validation", "dataset": "ceval/ceval-exam",
    "dataset_revision": REVISION, "model": "Qwen/Qwen3-8B",
    "model_revision": "b968826d9c46dd6066d109eabc6255188de91218",
    "precision": "NF4, double quantization, BF16 compute",
    "num_fewshot": 5, "sampling": "first five dev examples",
    "scoring": "standard harness multiple-choice loglikelihood, answer-only",
    "apply_chat_template": False, "max_prompt_tokens": max_prompt_tokens,
    "subjects": subjects,
    "versions": {name: importlib.metadata.version(name) for name in [
        "lm_eval", "torch", "transformers", "accelerate", "bitsandbytes", "datasets",
    ]},
}
(ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
config = {
    "model": "qwen_nf4", "model_args": {"pretrained": str(MODEL), "dtype": "bfloat16", "max_length": 8192},
    "tasks": ["ceval_local_validation"], "include_path": str(TASKS),
    "num_fewshot": 5, "batch_size": 8, "device": "cuda",
    "log_samples": True, "output_path": str(ROOT / "results"),
    "seed": [0, 1234, 1234, 1234],
}
(ROOT / "run.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
print(f"Prepared {len(subjects)} subjects, 1346 validation questions; longest prompt: {max_prompt_tokens} tokens", flush=True)
