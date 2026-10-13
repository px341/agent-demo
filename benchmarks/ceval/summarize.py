"""Audit saved C-Eval predictions and produce a readable report."""
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
manifest = json.loads((ROOT / "manifest.json").read_text())
mapping = json.loads((ROOT / "subject_mapping.json").read_text())
result_path = max((ROOT / "results").rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
result = json.loads(result_path.read_text())
timestamp = result_path.name.removeprefix("results_").removesuffix(".json")
rows = []
subject_scores = []
categories = defaultdict(lambda: {"correct": 0, "total": 0})

for subject in manifest["subjects"]:
    name, task = subject["subject"], subject["task"]
    path = result_path.parent / f"samples_{task}_{timestamp}.jsonl"
    samples = [json.loads(line) for line in path.read_text().splitlines() if line]
    assert len(samples) == subject["questions"]
    assert len({sample["doc_id"] for sample in samples}) == len(samples)
    assert result["n-samples"][task]["effective"] == len(samples)
    correct_count = 0
    for sample in samples:
        scores = [float(response[0]) for response in sample["filtered_resps"]]
        assert len(scores) == 4
        prediction = "ABCD"[max(range(4), key=lambda i: scores[i])]
        gold = sample["doc"]["answer"]
        assert "ABCD"[int(sample["target"])] == gold
        correct = int(prediction == gold)
        assert correct == sample["acc"] == sample["acc_norm"]
        correct_count += correct
        rows.append({
            "subject": name, "subject_zh": mapping[name][1], "category": mapping[name][2],
            "doc_id": sample["doc_id"], "gold": gold, "prediction": prediction,
            "correct": correct, **{f"logprob_{letter}": score for letter, score in zip("ABCD", scores)},
        })
    accuracy = correct_count / len(samples)
    assert abs(accuracy - result["results"][task]["acc,none"]) < 1e-12
    categories[mapping[name][2]]["correct"] += correct_count
    categories[mapping[name][2]]["total"] += len(samples)
    subject_scores.append({
        "subject": name, "subject_zh": mapping[name][1], "category": mapping[name][2],
        "correct": correct_count, "total": len(samples), "accuracy": accuracy,
    })

assert len(rows) == 1346 and len(subject_scores) == 52
correct = sum(row["correct"] for row in rows)
accuracy = correct / len(rows)
assert abs(accuracy - result["results"]["ceval_local_validation"]["acc,none"]) < 1e-12
macro = sum(s["accuracy"] for s in subject_scores) / len(subject_scores)
for value in categories.values():
    value["accuracy"] = value["correct"] / value["total"]

summary = {
    "status": "PASS", "benchmark": "C-Eval validation", "model": "Qwen3-8B",
    "correct": correct, "questions": len(rows), "subjects": len(subject_scores),
    "accuracy": accuracy, "macro_subject_accuracy": macro,
    "evaluation_seconds": float(result["total_evaluation_time_seconds"]),
    "settings": {"precision": manifest["precision"], "num_fewshot": 5, "batch_size_per_gpu": 8,
                 "gpu_indices": [0, 2, 3], "scoring": manifest["scoring"], "chat_template": False},
    "categories": dict(categories), "subject_scores": subject_scores,
    "raw_result": str(result_path), "all_predictions_audited": True,
    "dataset_revision": manifest["dataset_revision"], "model_revision": manifest["model_revision"],
}
(ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
with (ROOT / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

labels = {"STEM": "理工科", "Social Science": "社会科学", "Humanities": "人文", "Other": "其他专业"}
date = datetime.fromtimestamp(result["date"], ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
lines = [
    "# Qwen3-8B C-Eval 实测", "",
    f"完整验证集准确率：**{accuracy:.2%}（{correct}/{len(rows)}）**。52 个学科准确率的等权平均为 **{macro:.2%}**。",
    f"框架记录的评测耗时为 **{summary['evaluation_seconds']:.2f} 秒**，包括模型加载、数据与提示构建和评分；不包括安装依赖及下载数据。",
    "", f"运行日期：{date}（Asia/Shanghai）。", "",
    "## 评测口径", "",
    "- 模型：官方 Qwen/Qwen3-8B，本地已校验权重。",
    "- 精度：NF4 4-bit、双重量化、BF16 计算，与 llm-chat 默认加载设置一致。",
    "- 数据：C-Eval 的完整 val split，共 52 个学科、1,346 道题。每科使用独立 dev split 的全部 5 道示例。",
    "- 模板与指标：lm-evaluation-harness 0.4.13 的标准 C-Eval 模板，多选项对数概率评分；每题取 A/B/C/D 中得分最高的选项。",
    "- 评分为 answer-only，不使用对话模板或思维链生成。整体准确率按题目加权；另外报告按学科等权平均。",
    "- 0、2、3 号 RTX 3090 数据并行，每卡 batch size=8；所有题目都完成评分。最长提示为 1,195 token，配置上限为 8,192。",
    "- Python/NumPy/Torch/fewshot seed：0/1234/1234/1234。所有预测数量、唯一 doc_id、标准答案、分科准确率及整体加权结果均已独立核对。",
    "", "该成绩对应上述本地验证集配置。与其他报告比较时，需要匹配数据 split、提示模板、量化精度和评分方式。",
    "", "## 分类成绩", "", "| 类别 | 正确 / 题数 | 准确率 |", "|---|---:|---:|",
]
for category in ["STEM", "Social Science", "Humanities", "Other"]:
    value = categories[category]
    lines.append(f"| {labels[category]} | {value['correct']} / {value['total']} | {value['accuracy']:.2%} |")
lines += ["", "## 各学科成绩", "", "| 学科 | 类别 | 正确 / 题数 | 准确率 |", "|---|---|---:|---:|"]
for subject in sorted(subject_scores, key=lambda s: (-s["accuracy"], s["subject"])):
    lines.append(f"| {subject['subject_zh']} | {labels[subject['category']]} | {subject['correct']} / {subject['total']} | {subject['accuracy']:.2%} |")
lines += [
    "", "## 复现与文件", "", "```bash", "conda activate llm",
    "bash benchmarks/ceval/run.sh", "python benchmarks/ceval/summarize.py", "```", "",
    "run.sh 使用已下载的固定版本数据和本地模型，请先确认 0、2、3 号 GPU 有足够可用显存。",
    "prepare.py 保留框架标准题目与 few-shot 模板，将数据读取改为固定 snapshot 的本地 parquet 文件；",
    "run.py 仅指定模型的 BitsAndBytesConfig，评分、数据并行和统计均由原版 lm-evaluation-harness 完成。",
    "", "- manifest.json：固定模型/数据 revision、每科数据 SHA256、运行库版本。",
    "- requirements.lock.txt：评测环境的精确包版本。",
    "- summary.json：核对后的总成绩和分科统计。",
    "- predictions.csv：全部 1,346 道题的标准答案、预测、正确标志和四个选项得分。",
    f"- 原始框架结果（服务器本地，不纳入 Git）：`{result_path.relative_to(ROOT)}`。",
    "- results/ 下的 samples_*.jsonl：每题原文、完整提示与模型输出；run.log 为运行日志。",
    "", "## 来源", "",
    "- [C-Eval 官方仓库](https://github.com/hkust-nlp/ceval)",
    "- [C-Eval 官方数据](https://huggingface.co/datasets/ceval/ceval-exam)",
    "- [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)",
    f"- 模型 revision：`{manifest['model_revision']}`。",
    f"- 数据 revision：`{manifest['dataset_revision']}`。",
]
(ROOT / "REPORT.md").write_text("\n".join(lines) + "\n")
print(json.dumps({k: summary[k] for k in ["status", "correct", "questions", "accuracy", "macro_subject_accuracy", "evaluation_seconds", "categories"]}, ensure_ascii=False, indent=2))
