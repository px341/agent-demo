"""Run one GPU shard of the local RAG evaluation and checkpoint every batch."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=3)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    case_path = ROOT / "cases.jsonl"
    assert hashlib.sha256(case_path.read_bytes()).hexdigest() == manifest["cases_sha256"]
    all_cases = [json.loads(line) for line in case_path.read_text().splitlines()]
    assigned = all_cases[args.rank::args.world_size]
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    result_path = output / f"predictions_rank{args.rank}.jsonl"
    # Checkpoints are specific to this fixed set of prompts and generation settings.
    checkpoint = output / f"settings_rank{args.rank}.json"
    settings = {"cases_sha256": manifest["cases_sha256"], "max_new_tokens": 256,
                "greedy": True, "world_size": args.world_size, "rank": args.rank,
                "model_revision": manifest["model_revision"], "precision": manifest["precision"]}
    if checkpoint.exists():
        assert json.loads(checkpoint.read_text()) == settings, "Incompatible prior checkpoint"
    checkpoint.write_text(json.dumps(settings, indent=2) + "\n")
    done = set()
    if result_path.exists():
        previous = [json.loads(line) for line in result_path.read_text().splitlines() if line]
        done = {row["id"] for row in previous}
        assert len(done) == len(previous)
        assert done <= {row["id"] for row in assigned}
    pending = sorted([case for case in assigned if case["id"] not in done], key=lambda c: (-c["input_tokens"], c["id"]))
    print(f"rank={args.rank} physical_gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} pending={len(pending)}", flush=True)
    model_path = "/var/tmp/wangpan-local-llm/models/Qwen3-8B"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16,
                                                device_map={"": 0}, quantization_config=quantization).eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    batches, generated_tokens = 0, 0
    with result_path.open("a") as stream:
        index = 0
        while index < len(pending):
            # Keep at most 24,576 padded prompt tokens per batch on each 24 GiB card.
            size = min(8, max(1, 24576 // pending[index]["input_tokens"]), len(pending) - index)
            batch = pending[index:index + size]
            inputs = tokenizer([case["prompt"] for case in batch], return_tensors="pt", padding=True,
                               add_special_tokens=False).to("cuda:0")
            assert inputs.input_ids.shape[-1] + 256 <= 8192
            batch_start = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=256,
                                           pad_token_id=tokenizer.eos_token_id, use_cache=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - batch_start
            for case, sequence in zip(batch, generated[:, inputs.input_ids.shape[1]:]):
                ids = sequence.tolist()
                # Padding shares the EOS id; count only actual output up to the first EOS.
                endings = [i for i, token in enumerate(ids) if token in eos_ids]
                count = endings[0] + 1 if endings else len(ids)
                prediction = tokenizer.decode(ids[:count], skip_special_tokens=True).strip()
                record = {"id": case["id"], "prediction": prediction, "generated_tokens": count,
                          "hit_output_limit": not bool(endings),
                          "input_tokens": case["input_tokens"], "batch_size": len(batch),
                          "batch_seconds": elapsed, "rank": args.rank}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                done.add(case["id"])
                generated_tokens += count
            stream.flush()
            batches += 1
            index += len(batch)
            progress = {"rank": args.rank, "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "done": len(done), "total": len(assigned), "batches": batches,
                        "generated_tokens": generated_tokens, "elapsed_seconds": time.perf_counter() - start,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / 1024**3,
                        "status": "complete" if len(done) == len(assigned) else "running"}
            temporary = output / f"progress_rank{args.rank}.tmp"
            temporary.write_text(json.dumps(progress, indent=2) + "\n")
            temporary.replace(output / f"progress_rank{args.rank}.json")
            print(f"rank {args.rank}: {len(done)}/{len(assigned)}, {progress['elapsed_seconds']:.1f}s", flush=True)
            del generated, inputs
    assert len(done) == len(assigned)


if __name__ == "__main__":
    main()
