"""Check the downloaded weight shards against their official SHA256 values."""
import hashlib
import json
from pathlib import Path

root = Path("/var/tmp/wangpan-local-llm")
expected = json.loads((Path(__file__).resolve().parent / "expected-weights.json").read_text())
model = root / "models/Qwen3-8B"
results = []
for item in expected:
    path = model / item["name"]
    assert path.stat().st_size == item["size"], f"Wrong size: {path}"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == item["sha256"], f"SHA256 mismatch: {path}"
    results.append({"name": item["name"], "sha256": digest, "status": "PASS"})
    print(f"SHA256 PASS: {item['name']}", flush=True)
(root / "model-integrity.json").write_text(json.dumps({"status": "PASS", "files": results}, indent=2) + "\n")
