"""Prepare complete RGB Chinese tests and a full MultiHop-RAG BM25 baseline."""
import bisect
import hashlib
import importlib.metadata
import json
import math
import random
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer

from metrics import retrieval_score

ROOT = Path(__file__).resolve().parent
SOURCES = Path("/var/tmp/wangpan-local-llm/benchmark-sources")
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)
MODEL = Path("/var/tmp/wangpan-local-llm/models/Qwen3-8B")
MH_REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
SNAPSHOT = Path("/var/tmp/wangpan-local-llm/huggingface/hub/datasets--yixuantt--MultiHopRAG/snapshots") / MH_REVISION
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
cases = []
started = time.perf_counter()

def add_case(case, messages):
    case["prompt"] = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    case["input_tokens"] = len(tokenizer.encode(case["prompt"], add_special_tokens=False))
    assert case["input_tokens"] + 256 <= 8192, (case["id"], case["input_tokens"])
    cases.append(case)

shutil.copyfile(SOURCES / "RGB/data/zh_refine.json", DATA / "rgb_zh_refine.jsonl")
shutil.copyfile(SOURCES / "RGB/config/instruction.yaml", DATA / "rgb_instruction.yaml")
rgb = [json.loads(line) for line in (DATA / "rgb_zh_refine.jsonl").read_text().splitlines() if line]
assert len(rgb) == 300 and len({row["id"] for row in rgb}) == 300
instruction = yaml.safe_load((DATA / "rgb_instruction.yaml").read_text())["zh"]
for noise in [0.0, 0.6]:
    negative_count = math.ceil(5 * noise)
    for row in rgb:
        assert len(row["positive"]) >= 5 - negative_count
        assert len(row["negative"]) >= negative_count
        docs = row["positive"][:5 - negative_count] + row["negative"][:negative_count]
        random.Random(2333).shuffle(docs)  # Same per-example seed used upstream.
        add_case({
            "id": f"rgb_zh_{noise}_{row['id']}", "benchmark": "RGB", "condition": f"noise_{noise}",
            "source_id": row["id"], "query": row["query"], "answer": row["answer"],
            "noise_rate": noise, "docs": docs,
        }, [
            {"role": "system", "content": instruction["system"]},
            {"role": "user", "content": instruction["instruction"].format(QUERY=row["query"], DOCS="\n".join(docs))},
        ])

for name in ["corpus.json", "MultiHopRAG.json"]:
    shutil.copyfile(SNAPSHOT / name, DATA / name)
corpus = json.loads((DATA / "corpus.json").read_text())
queries = json.loads((DATA / "MultiHopRAG.json").read_text())
assert len(corpus) == 609 and len(queries) == 2556
assert len({row["query"] for row in queries}) == 2556
chunks = []
for document_id, document in enumerate(corpus):
    body = document["body"]
    offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    starts = [offset[0] for offset in offsets]
    start = 0
    while start < len(offsets):
        end = min(start + 256, len(offsets))
        char_start, char_end = offsets[start][0], offsets[end - 1][1]
        # Prefer a sentence/paragraph boundary within the latter half of a window.
        if end < len(offsets):
            text = body[char_start:char_end]
            boundaries = [m.end() for m in re.finditer(r"[.!?](?:\s+|$)|\n\n", text)]
            if boundaries and boundaries[-1] > len(text) / 2:
                char_end = char_start + boundaries[-1]
                end = max(start + 1, bisect.bisect_left(starts, char_end))
        text = (f"title: {document['title']}\nsource: {document['source']}\n"
                f"published_at: {document['published_at']}\n\n{body[char_start:char_end]}")
        chunks.append({"chunk_id": len(chunks), "document_id": document_id,
                       "title": document["title"], "text": text,
                       "char_start": char_start, "char_end": char_end})
        if end == len(offsets):
            break
        start = max(start + 1, end - 25)
(DATA / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False) + "\n")

def terms(text):
    return re.findall(r"[a-z0-9]+", text.lower())

print(f"Indexing {len(chunks)} chunks from {len(corpus)} documents", flush=True)
bm25 = BM25Okapi([terms(chunk["text"]) for chunk in chunks])
retrieval_rows = []
prefix = (
    "Below is a question followed by some context from different sources. "
    "Please answer the question based on the context. The answer to the "
    "question is a word or entity. If the provided information is "
    "insufficient to answer the question, respond 'Insufficient Information'. "
    "Answer directly without explanation."
)
for index, row in enumerate(queries):
    scores = np.asarray(bm25.get_scores(terms(row["query"])))
    # Deterministic tie-breaking by corpus chunk index.
    ranked = np.lexsort((np.arange(len(scores)), -scores))[:10]
    documents = [chunks[int(i)] for i in ranked]
    texts = [d["text"] for d in documents]
    facts = [e["fact"] for e in row["evidence_list"]]
    metrics = retrieval_score(texts, facts) if row["question_type"] != "null_query" else None
    retrieval = {
        "id": f"multihop_{index}", "query": row["query"], "question_type": row["question_type"],
        "gold_facts": facts, "retrieval_metrics": metrics,
        "retrieved": [{"chunk_id": d["chunk_id"], "document_id": d["document_id"],
                       "title": d["title"], "score": float(scores[int(i)])}
                      for i, d in zip(ranked, documents)],
    }
    retrieval_rows.append(retrieval)
    context = "\n\n--------------\n\n".join(texts)
    add_case({
        "id": retrieval["id"], "benchmark": "MultiHop-RAG", "condition": "bm25_top10",
        "query": row["query"], "answer": row["answer"], "question_type": row["question_type"],
        "retrieved_chunk_ids": [d["chunk_id"] for d in documents],
    }, [{"role": "user", "content": f"{prefix}\n\nQuestion: {row['query']}\n\nContext:\n\n{context}"}])
    if (index + 1) % 500 == 0:
        print(f"Retrieved {index + 1}/{len(queries)} questions", flush=True)

with (ROOT / "cases.jsonl").open("w") as stream:
    for case in cases:
        stream.write(json.dumps(case, ensure_ascii=False) + "\n")
with (ROOT / "retrieval.jsonl").open("w") as stream:
    for row in retrieval_rows:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
assert len(cases) == 3156 and len({c["id"] for c in cases}) == len(cases)
manifest = {
    "model": "Qwen/Qwen3-8B", "model_revision": "b968826d9c46dd6066d109eabc6255188de91218",
    "precision": "NF4 4-bit, double quantization, BF16 compute", "enable_thinking": False,
    "decoding": "greedy", "max_new_tokens": 256, "max_context_tokens": 8192,
    "rgb": {"git_revision": subprocess.check_output(["git", "-C", str(SOURCES / "RGB"), "rev-parse", "HEAD"], text=True).strip(),
            "language": "Chinese", "dataset": "zh_refine", "questions": 300,
            "conditions": [0.0, 0.6], "passage_num": 5, "shuffle_seed": 2333,
            "prompt": "upstream config/instruction.yaml", "metric": "upstream required-answer substring matching"},
    "multihop": {"dataset_revision": MH_REVISION,
                 "git_revision": subprocess.check_output(["git", "-C", str(SOURCES / "MultiHop-RAG"), "rev-parse", "HEAD"], text=True).strip(),
                 "questions": 2556, "corpus_documents": 609, "chunks": len(chunks),
                 "retriever": "BM25Okapi", "bm25_k1": 1.5, "bm25_b": 0.75, "bm25_epsilon": 0.25,
                 "chunk_tokens": 256, "chunk_overlap_tokens": 25,
                 "chunker": "Qwen token offsets, prefer sentence boundaries in latter half of window",
                 "metadata": ["title", "source", "published_at"], "top_k": 10,
                 "prompt": "upstream qa_llama.py build_prompt", "null_queries_in_qa": True,
                 "null_queries_in_retrieval_metrics": False},
    "total_generations": len(cases), "max_input_tokens": max(c["input_tokens"] for c in cases),
    "prepare_seconds": time.perf_counter() - started,
    "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.iterdir() if p.is_file()},
    "cases_sha256": hashlib.sha256((ROOT / "cases.jsonl").read_bytes()).hexdigest(),
    "versions": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "bitsandbytes", "rank-bm25", "numpy"]},
}
(ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(f"Prepared {len(cases)} generations; max input {manifest['max_input_tokens']} tokens in {manifest['prepare_seconds']:.1f}s", flush=True)
