# 评测与复现

## SWE-bench Verified Mini

2026 年 12 月复测了上轮未通过的五道 Django 和 Sphinx 题。Kimi `low` 首轮为 0/5，经过针对性修复，15 次尝试后五题均获官方评分器判定通过。这组结果只覆盖选出的五题。

[逐题原因、补丁和旧版兼容性](swebench/REPORT.md) · [核验与复跑说明](swebench/README.md) · [逐次结果](swebench/results/summary.json)

## 本地 LLM 与 RAG 评测基线

2026-10-12 在本服务器完成评测。生成模型为固定版本的 Qwen3-8B，使用 NF4 四位量化、双重量化和 BF16 计算。

| 基准 | 规模 | 指标 | 结果 |
|---|---:|---|---:|
| [C-Eval 验证集](ceval/REPORT.md) | 1,346 题、52 学科 | 按题加权准确率 | 77.49% |
| [RGB 中文，无噪声](rag/REPORT.md) | 300 题 | 所需答案组命中率 | 98.67% |
| [RGB 中文，60% 噪声](rag/REPORT.md) | 300 题 | 所需答案组命中率 | 97.00% |
| [MultiHop-RAG](rag/REPORT.md) | 2,556 题、609 篇文章 | 规范化 EM / 词级 F1 | 63.15% / 64.26% |

C-Eval 使用标准五样例提示和选项对数概率评分。RGB 使用预提供文档，仅覆盖中文主测试的两个噪声条件。MultiHop-RAG 使用实际 BM25 Top-10 检索和关闭思考的直接回答。指标定义、配置与分项结果见各报告；这些成绩对应本地基线，不构成与其他系统的同条件对照。

### 环境与运行

Conda 环境名为 `llm`，服务器上的目录为 `/media/hd1/wangpan/conda/envs/llm`。
Python 为 3.11，PyTorch 为 2.7.1+cu118。下载、聊天、权重校验和环境重建说明见 [local_llm/README.md](local_llm/README.md)。

在仓库根目录运行：

```bash
conda activate llm
python benchmarks/local_llm/run_llm.py "你好"
bash benchmarks/ceval/run.sh
python benchmarks/ceval/summarize.py
bash benchmarks/rag/run.sh
```

当前脚本保留本服务器的绝对路径：Conda 初始化脚本为 `/home/wangpan/miniconda3/etc/profile.d/conda.sh`，模型与缓存根目录为 `/var/tmp/wangpan-local-llm`。在其他机器复现时需要调整对应路径。

评测脚本默认离线读取已下载的数据和模型，不负责首次下载全部基准。首次准备需满足以下条件：

- 将模型下载到 `/var/tmp/wangpan-local-llm/models/Qwen3-8B`，revision 见 `manifest.json`。
- 将 `ceval/ceval-exam` 和 `yixuantt/MultiHopRAG` 的固定 revision 下载至 `/var/tmp/wangpan-local-llm/huggingface` 下的标准 Hugging Face snapshot 缓存；数据 revision 见各 `manifest.json`。
- 在 `/var/tmp/wangpan-local-llm/benchmark-sources/` 克隆 RGB 和 MultiHop-RAG 官方仓库，并切换到 `rag/manifest.json` 中记录的源码 revision。
- 确认空闲 GPU：C-Eval 默认使用 0、2、3 号卡；RAG 最多自动选择两张可用显存不少于 22,000 MiB 的卡。

各评测目录的 `requirements.lock.txt` 记录实际运行环境。恢复 CUDA 11.8 PyTorch 时，先使用 `local_llm/README.md` 中的官方 wheel 安装命令，再安装对应依赖。

### 保存范围与结果核查

仓库保存运行和评分脚本、依赖版本、模型及数据 revision、SHA256、报告、汇总和逐题预测。`rag/scorer_validation.json` 保存本轮与官方评分实现逐题核对的结果。

模型权重、下载数据、C-Eval 原始样本、RAG 完整提示、检索明细、checkpoint 和日志保留在本地并由 `.gitignore` 排除。重新执行准备和评测脚本可生成这些文件；`summarize.py` 需要这些本地原始文件，不能仅凭仓库中的汇总运行。

RAG 在相同设置下可以从 checkpoint 续跑。开始独立实验或更改配置时，请先另存已有结果并移走 `rag/outputs/`，避免复用旧预测。运行脚本会更新报告与汇总，保存历史基线后再开展新实验。
