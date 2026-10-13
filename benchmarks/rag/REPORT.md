# Qwen3-8B：RGB 与 MultiHop-RAG 实测

全部 3,156 次生成已完成，未抽样。每条预测都与固定题目 ID 核对，结果如下。

| 基准 / 条件 | 题数 | 指标 | 分数 |
|---|---:|---|---:|
| RGB 中文，无噪声 | 300 | 答案命中率（296/300） | 98.67% |
| RGB 中文，60% 噪声 | 300 | 答案命中率（291/300） | 97.00% |
| MultiHop-RAG | 2,556 | 严格 Exact Match | 63.15% |
| MultiHop-RAG | 2,556 | 标准词级 F1 | 64.26% |
| MultiHop-RAG | 2,556 | 官方词重叠命中率 | 59.51% |

## MultiHop-RAG 检索结果

| 指标 | 分数 |
|---|---:|
| Hits@4 | 73.35% |
| Hits@10 | 87.05% |
| MRR@10 | 58.19% |
| upstream_MAP@10 | 29.45% |
| evidence_recall@10 | 56.83% |
| all_evidence_coverage@10 | 29.49% |

检索指标按官方代码的事实文本子串规则匹配，排除 301 道 null_query，分母为 2,255。
官方 MAP@10 保留其代码定义；额外报告 evidence_recall@10（找到的金标事实比例）和 all_evidence_coverage@10（全部事实被检索到的题目比例）。

## MultiHop-RAG 分题型答案结果

| 题型 | 题数 | EM | 词级 F1 | 官方词重叠命中率 |
|---|---:|---:|---:|---:|
| inference_query | 816 | 88.11% | 90.45% | 91.05% |
| comparison_query | 856 | 49.88% | 50.93% | 40.54% |
| temporal_query | 583 | 45.28% | 45.35% | 38.94% |
| null_query | 301 | 67.77% | 67.83% | 67.77% |

## 按证据覆盖情况分组

只统计 2,255 道有答案题；分组表示检索得到的上下文是否包含金标事实。

| 证据覆盖 | 题数 | EM | 词级 F1 |
|---|---:|---:|---:|
| 全部 | 665 | 60.45% | 61.19% |
| 部分 | 1298 | 64.56% | 66.28% |
| 无命中 | 292 | 58.22% | 58.63% |

## 配置与口径

- 生成模型：已校验的本地 Qwen3-8B，NF4 4-bit / 双重量化 / BF16 计算。
- 解码：Qwen 对话模板、enable_thinking=False、greedy、最多生成 256 token；完整提示均未截断。
- 最长输入 3318 token，上限 8,192。
- RGB：使用官方 zh_refine 的全部 300 道中文问题；每题 5 篇预提供文档，无噪声为 5 正例，60% 噪声为 2 正例加 3 负例；每题按官方 seed=2333 打乱文档。
- RGB 使用官方 system / instruction 模板及包含所有所需答案组、组内允许任一别名的子串匹配。此轮覆盖中文噪声鲁棒性主测试的两个条件。
- MultiHop-RAG：完整 609 篇 corpus，只以 query 做 BM25 检索；答案和 evidence_list 不参与建索引或排名。
- 切块：使用 Qwen tokenizer 的 offset，正文窗口最大 256 token，尽量在句子边界结束，重叠 25 token。每片段包含标题、来源和发布日期。
- BM25Okapi：k1=1.5、b=0.75、epsilon=0.25；英文/数字正则分词；分数相同时按 chunk_id 排序；top-10 片段全部提供给生成模型。
- MultiHop-RAG 采用官方 qa_llama.py 的直接作答提示。官方 QA 指标按原始字符串小写分词，命中任意相同单词即通过，并保留标点；它不做本文 EM/F1 的标点及冠词规范化。
- 两种评分预处理不同，官方词重叠分数与规范化 EM/F1 不构成严格包含关系。例如 Yes. 对 yes，规范化 EM 可通过，官方原始词匹配会失败。
- 严格 EM 与标准词级 F1 使用大小写、英文标点、冠词和空白规范化。2556 题均纳入答案统计，包括 301 道无答案题。
- RGB 本轮评估固定检索上下文后的回答质量；MultiHop-RAG 本轮评估上述 BM25 + Qwen 本地 RAG 基线。比较其他论文结果时需匹配检索器、切块、上下文和生成配置。

生成墙钟时间（含模型加载）：1729.36 秒；检索与数据准备：238.13 秒。GPU：[2, 3]。
输出达到 256 token 上限：1 条；空输出：0 条。

## 复现

```bash
conda activate llm
bash benchmarks/rag/run.sh
```

官方数据和所用模型已在服务器本地保存。依赖精确版本在 requirements.lock.txt 中；manifest.json 保存数据/源码 revision、文件 SHA256 和评测参数。
原始 prompts 为 cases.jsonl；检索排名与金标事实为 retrieval.jsonl；输出 checkpoint 在 outputs/；全部逐题分数为 scored_predictions.jsonl 与 predictions.csv。

## 来源

- [RGB 官方仓库](https://github.com/chen700564/RGB)
- [MultiHop-RAG 官方仓库](https://github.com/yixuantt/MultiHop-RAG)
- [MultiHop-RAG 官方数据](https://huggingface.co/datasets/yixuantt/MultiHopRAG)
- RGB 源码 revision：`65ec39e40e7dc9abb50e9bf1b4f32be3f6f16615`。
- MultiHop 源码 revision：`c1c1287aa60a94acf9c4d20c891c9cd611a0f6e8`。
- MultiHop 数据 revision：`71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82`。
