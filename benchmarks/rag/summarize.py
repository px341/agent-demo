"""Audit every RAG prediction and save metrics and a report."""
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from metrics import qa_score, rgb_score

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "manifest.json").read_text())
cases = [json.loads(line) for line in (ROOT / "cases.jsonl").read_text().splitlines()]
outputs = ROOT / "outputs"
runtime_path = outputs / "runtime.json"
runtime = json.loads(runtime_path.read_text())
predictions = {}
for path in sorted(outputs.glob("predictions_rank*.jsonl")):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        assert row["id"] not in predictions, f"Duplicate: {row['id']}"
        predictions[row["id"]] = row
assert set(predictions) == {case["id"] for case in cases}
assert len(predictions) == manifest["total_generations"] == 3156
retrieval = [json.loads(line) for line in (ROOT / "retrieval.jsonl").read_text().splitlines()]
retrieval_by_id = {row["id"]: row for row in retrieval}
if "end_time" not in runtime:
    runtime["end_time"] = time.time()
    runtime_path.write_text(json.dumps(runtime, indent=2) + "\n")

scores = defaultdict(list)
rows = []
for case in cases:
    prediction = predictions[case["id"]]
    row = {"id": case["id"], "benchmark": case["benchmark"], "condition": case["condition"],
           "query": case["query"], "gold": json.dumps(case["answer"], ensure_ascii=False),
           "prediction": prediction["prediction"], "hit_output_limit": prediction["hit_output_limit"]}
    if case["benchmark"] == "RGB":
        row["answer_hit"] = int(rgb_score(prediction["prediction"], case["answer"]))
        scores[case["condition"]].append(row["answer_hit"])
    else:
        row["question_type"] = case["question_type"]
        row.update(qa_score(prediction["prediction"], case["answer"]))
        retrieved = retrieval_by_id[case["id"]]["retrieval_metrics"]
        if retrieved is not None:
            coverage = "full" if retrieved["all_evidence_coverage@10"] else "partial" if retrieved["Hits@10"] else "none"
            row["evidence_coverage"] = coverage
            scores[f"coverage_{coverage}_exact_match"].append(row["exact_match"])
            scores[f"coverage_{coverage}_token_f1"].append(row["token_f1"])
        for metric in ["exact_match", "token_f1", "upstream_word_overlap_hit"]:
            scores[f"multihop_{metric}"].append(row[metric])
            scores[f"{case['question_type']}_{metric}"].append(row[metric])
    rows.append(row)
assert len(scores["noise_0.0"]) == len(scores["noise_0.6"]) == 300
assert len(scores["multihop_exact_match"]) == 2556
eligible = [row for row in retrieval if row["retrieval_metrics"] is not None]
assert len(retrieval) == 2556 and len(eligible) == 2255
retrieval_metrics = {name: sum(row["retrieval_metrics"][name] for row in eligible) / len(eligible)
                     for name in eligible[0]["retrieval_metrics"]}
progress = [json.loads(path.read_text()) for path in sorted(outputs.glob("progress_rank*.json"))]
assert sum(p["done"] for p in progress) == 3156 and all(p["status"] == "complete" for p in progress)
summary = {
    "status": "PASS", "model": "Qwen3-8B NF4", "all_predictions_audited": True,
    "total_generations": 3156,
    "rgb": {condition: {"questions": len(values), "correct": sum(values), "answer_hit_rate": sum(values) / len(values)}
            for condition, values in scores.items() if condition.startswith("noise_")},
    "multihop": {"questions": 2556, "retrieval_queries": 2255,
                 "qa_metrics": {metric: sum(scores[f"multihop_{metric}"]) / 2556
                                for metric in ["exact_match", "token_f1", "upstream_word_overlap_hit"]},
                 "retrieval_metrics": retrieval_metrics,
                 "qa_by_evidence_coverage": {kind: {"questions": len(scores[f"coverage_{kind}_exact_match"]),
                                                   **{metric: sum(scores[f"coverage_{kind}_{metric}"]) / len(scores[f"coverage_{kind}_{metric}"])
                                                      for metric in ["exact_match", "token_f1"]}}
                                             for kind in ["full", "partial", "none"] if scores[f"coverage_{kind}_exact_match"]},
                 "question_types": {kind: {"questions": len(scores[f"{kind}_exact_match"]),
                                           **{metric: sum(scores[f"{kind}_{metric}"]) / len(scores[f"{kind}_{metric}"])
                                              for metric in ["exact_match", "token_f1", "upstream_word_overlap_hit"]}}
                                    for kind in ["inference_query", "comparison_query", "temporal_query", "null_query"]}},
    "generation_wall_seconds": runtime["end_time"] - runtime["start_time"],
    "prepare_seconds": manifest["prepare_seconds"], "gpu_indices": runtime["gpu_indices"],
    "output_limit_hits": sum(p["hit_output_limit"] for p in predictions.values()),
    "empty_predictions": sum(not p["prediction"].strip() for p in predictions.values()),
    "workers": progress,
}
(ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
fields = list(dict.fromkeys(key for row in rows for key in row))
with (ROOT / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
with (ROOT / "scored_predictions.jsonl").open("w") as stream:
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
mh = summary["multihop"]
lines = [
    "# Qwen3-8B：RGB 与 MultiHop-RAG 实测", "",
    "全部 3,156 次生成已完成，未抽样。每条预测都与固定题目 ID 核对，结果如下。", "",
    "| 基准 / 条件 | 题数 | 指标 | 分数 |", "|---|---:|---|---:|",
]
for noise in ["noise_0.0", "noise_0.6"]:
    value = summary["rgb"][noise]
    label = "无噪声" if noise == "noise_0.0" else "60% 噪声"
    lines.append(f"| RGB 中文，{label} | 300 | 答案命中率（{value['correct']}/300） | {value['answer_hit_rate']:.2%} |")
for label, key in [("严格 Exact Match", "exact_match"), ("标准词级 F1", "token_f1"), ("官方词重叠命中率", "upstream_word_overlap_hit")]:
    lines.append(f"| MultiHop-RAG | 2,556 | {label} | {mh['qa_metrics'][key]:.2%} |")
lines += ["", "## MultiHop-RAG 检索结果", "", "| 指标 | 分数 |", "|---|---:|"]
for key, value in retrieval_metrics.items():
    lines.append(f"| {key} | {value:.2%} |")
lines += [
    "", "检索指标按官方代码的事实文本子串规则匹配，排除 301 道 null_query，分母为 2,255。",
    "官方 MAP@10 保留其代码定义；额外报告 evidence_recall@10（找到的金标事实比例）和 all_evidence_coverage@10（全部事实被检索到的题目比例）。",
    "", "## MultiHop-RAG 分题型答案结果", "", "| 题型 | 题数 | EM | 词级 F1 | 官方词重叠命中率 |", "|---|---:|---:|---:|---:|",
]
for kind, value in mh["question_types"].items():
    lines.append(f"| {kind} | {value['questions']} | {value['exact_match']:.2%} | {value['token_f1']:.2%} | {value['upstream_word_overlap_hit']:.2%} |")
lines += ["", "## 按证据覆盖情况分组", "", "只统计 2,255 道有答案题；分组表示检索得到的上下文是否包含金标事实。", "",
          "| 证据覆盖 | 题数 | EM | 词级 F1 |", "|---|---:|---:|---:|"]
for kind, value in mh["qa_by_evidence_coverage"].items():
    label = {"full": "全部", "partial": "部分", "none": "无命中"}[kind]
    lines.append(f"| {label} | {value['questions']} | {value['exact_match']:.2%} | {value['token_f1']:.2%} |")
lines += [
    "", "## 配置与口径", "",
    "- 生成模型：已校验的本地 Qwen3-8B，NF4 4-bit / 双重量化 / BF16 计算。",
    "- 解码：Qwen 对话模板、enable_thinking=False、greedy、最多生成 256 token；完整提示均未截断。",
    f"- 最长输入 {manifest['max_input_tokens']} token，上限 8,192。",
    "- RGB：使用官方 zh_refine 的全部 300 道中文问题；每题 5 篇预提供文档，无噪声为 5 正例，60% 噪声为 2 正例加 3 负例；每题按官方 seed=2333 打乱文档。",
    "- RGB 使用官方 system / instruction 模板及包含所有所需答案组、组内允许任一别名的子串匹配。此轮覆盖中文噪声鲁棒性主测试的两个条件。",
    "- MultiHop-RAG：完整 609 篇 corpus，只以 query 做 BM25 检索；答案和 evidence_list 不参与建索引或排名。",
    "- 切块：使用 Qwen tokenizer 的 offset，正文窗口最大 256 token，尽量在句子边界结束，重叠 25 token。每片段包含标题、来源和发布日期。",
    "- BM25Okapi：k1=1.5、b=0.75、epsilon=0.25；英文/数字正则分词；分数相同时按 chunk_id 排序；top-10 片段全部提供给生成模型。",
    "- MultiHop-RAG 采用官方 qa_llama.py 的直接作答提示。官方 QA 指标按原始字符串小写分词，命中任意相同单词即通过，并保留标点；它不做本文 EM/F1 的标点及冠词规范化。",
    "- 两种评分预处理不同，官方词重叠分数与规范化 EM/F1 不构成严格包含关系。例如 Yes. 对 yes，规范化 EM 可通过，官方原始词匹配会失败。",
    "- 严格 EM 与标准词级 F1 使用大小写、英文标点、冠词和空白规范化。2556 题均纳入答案统计，包括 301 道无答案题。",
    "- RGB 本轮评估固定检索上下文后的回答质量；MultiHop-RAG 本轮评估上述 BM25 + Qwen 本地 RAG 基线。比较其他论文结果时需匹配检索器、切块、上下文和生成配置。",
    "",
    f"生成墙钟时间（含模型加载）：{summary['generation_wall_seconds']:.2f} 秒；检索与数据准备：{summary['prepare_seconds']:.2f} 秒。GPU：{summary['gpu_indices']}。",
    f"输出达到 256 token 上限：{summary['output_limit_hits']} 条；空输出：{summary['empty_predictions']} 条。",
    "", "## 复现", "", "```bash", "conda activate llm", "bash benchmarks/rag/run.sh", "```", "",
    "官方数据和所用模型已在服务器本地保存。依赖精确版本在 requirements.lock.txt 中；manifest.json 保存数据/源码 revision、文件 SHA256 和评测参数。",
    "原始 prompts 为 cases.jsonl；检索排名与金标事实为 retrieval.jsonl；输出 checkpoint 在 outputs/；全部逐题分数为 scored_predictions.jsonl 与 predictions.csv。",
    "", "## 来源", "",
    "- [RGB 官方仓库](https://github.com/chen700564/RGB)",
    "- [MultiHop-RAG 官方仓库](https://github.com/yixuantt/MultiHop-RAG)",
    "- [MultiHop-RAG 官方数据](https://huggingface.co/datasets/yixuantt/MultiHopRAG)",
    f"- RGB 源码 revision：`{manifest['rgb']['git_revision']}`。",
    f"- MultiHop 源码 revision：`{manifest['multihop']['git_revision']}`。",
    f"- MultiHop 数据 revision：`{manifest['multihop']['dataset_revision']}`。",
]
(ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
print(json.dumps({key: summary[key] for key in ["status", "rgb", "multihop", "generation_wall_seconds", "output_limit_hits"]}, ensure_ascii=False, indent=2))
