"""Download the pinned official Qwen3-8B snapshot to the system disk."""
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "/var/tmp/wangpan-local-llm/huggingface")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, snapshot_download

repo = "Qwen/Qwen3-8B"
revision = "b968826d9c46dd6066d109eabc6255188de91218"
destination = Path("/var/tmp/wangpan-local-llm/models/Qwen3-8B")
patterns = ["*.json", "*.safetensors", "merges.txt", "README.md", "LICENSE"]

print(f"Downloading {repo}@{revision} to {destination}", flush=True)
snapshot_download(
    repo_id=repo, revision=revision, local_dir=destination,
    allow_patterns=patterns, max_workers=4,
)
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
weights = [f for f in info.siblings if f.rfilename.endswith(".safetensors")]
for f in weights:
    path = destination / f.rfilename
    assert path.is_file() and path.stat().st_size == f.size, f"Incomplete weight: {path}"
metadata = {
    "repo_id": repo, "revision": revision, "path": str(destination),
    "weight_bytes": sum(f.size for f in weights),
    "weight_files": len(weights), "verified_sizes": True,
}
(destination.parent / "Qwen3-8B-install.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps(metadata, indent=2), flush=True)
