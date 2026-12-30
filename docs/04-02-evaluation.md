# 基准评测与归档复核

[验证与维护](04-00-operations.md) · [评测目录](../benchmarks/README.md)

## 两次 SWE-bench 实验

两批使用第三方 `MariusHobbhahn/swe-bench-verified-mini`，test 划分，revision `b316c349947c29963fce3f4a65967c9807a4b673`。不能把分母替换为完整 Verified，也不能把五道复测的成功补丁并入原来的 50 题。

| 范围 | 2026 年 10 月 7 日 | 2026 年 12 月五题复测 |
|---|---|---|
| 证据 | 运行实现 `40613f1`，归档提交 `8bbc537` | [逐题报告](../benchmarks/swebench/REPORT.md)、[逐次汇总](../benchmarks/swebench/results/summary.json) |
| 模型 | deepseek-flash，low | kimi-k3.2-flash-eco，low |
| 统计单位 | 50 个不同实例，每题一份最终预测 | 选择 12 月基线的五道未通过题，遇首次通过停止 |
| 结果 | 41/50，Django 23/25，Sphinx 18/25 | 首次 0/5，15 次尝试后累计 5/5，383 次模型请求 |
| 解释 | 8 个非空补丁未解决，另有 1 个空补丁。评分错误和基础设施失败均为 0 | 期间调整过提示和工具反馈，不能当成单次成功率 |

10 月 run ID 为 `verified-mini-50-20261007-163115`。归档记录每题最多 80 轮、每题 1,800 秒、命令 60 秒、请求 180 秒、SDK 重试 0 次。批次总时限途中由 7,200 秒增加到 21,600 秒。普通 CLI 的 15 轮默认值和 12 月的新压缩策略不代表当时配置。

## 从题目到判分

1. 在 `40613f1:myagent/swebench_mini.py` 中准备数据、核对基准提交及评分元数据。生成白名单只有 instance_id、repo、base_commit、problem_statement。
2. `benchmark_container.py` 建立逐题无网络、无宿主目录挂载的工具容器。`swebench.py` 调用隔离检查后运行 Agent。外部模型客户端在工具容器之外，生成阶段不注入日常会话记忆。
3. `sandbox_runner.py` 用临时索引对基准生成 diff，涵盖未忽略的新文件。即使耗尽轮数仍可提交当前补丁。随后写 predictions.jsonl 并封存。
4. `verify_seal` 检查文件摘要、逐题补丁和 ID 集合。`swebench_eval.py` 委托官方 harness，归档版本为 5.0.2。评分环境使用候选补丁和评测测试，关注目标测试 FAIL_TO_PASS 和回归测试 PASS_TO_PASS。以逐题 resolved 与汇总 resolved_ids 判定。
5. `django__django-12209` 到 80 轮仍通过，`django__django-12325` 正常结束却未通过，`sphinx-doc__sphinx-9461` 空补丁。生成退出原因与判分是两个维度。

## 无模型离线核算

在仓库根目录运行以下 Python。需要包含 `8bbc537` 的本地历史和 `3367b19`。浅克隆若缺少对象，可先查 `git branch -a` 和 `git cat-file -t 8bbc537`。10 月报告来自 `mutil-agent` 分支的归档，文件未放在当前主分支工作树内。使用原始 Git 字节避免检出换行转换。

```python
import hashlib, json, subprocess
def blob(ref, path):
    return subprocess.check_output(["git", "show", ref + ":" + path])

raw = blob("8bbc537", "docs/benchmarks/2026-10-07-verified-mini/official-report.json")
assert hashlib.sha256(raw).hexdigest() == "1c9f7ee331795a7febebf8920f636edaed866b563217987d24a6597757f33c19"
d = json.loads(raw)
s, r, u, e = [set(d[k + "_ids"]) for k in ("submitted", "resolved", "unresolved", "empty_patch")]
assert len(s) == len(d["submitted_ids"]) == d["total_instances"] == 50
assert r | u | e == s and len(r) + len(u) + len(e) == len(s)
assert r | u == set(d["completed_ids"])
assert not any(d[k + "_ids"] for k in ("error", "infra_failure", "ambiguous_failure", "incomplete"))
print("October", len(r), len(u), len(e), f"{len(r)/len(s):.0%}")

folder = "benchmarks/swebench/results/"
dec = json.loads(blob("3367b19", folder + "summary.json"))
groups = dec["attempts"]
assert len(groups) == 5 and sum(map(len, groups.values())) == 15
assert sum(x["model_calls"] for a in groups.values() for x in a) == 383
for key, rows in groups.items():
    assert rows[-1]["resolved"] and not any(x["resolved"] for x in rows[:-1])
    patch = blob("3367b19", folder + key + ".diff")
    assert hashlib.sha256(patch).hexdigest() == rows[-1]["patch_sha256"]
print("December", sum(a[0]["resolved"] for a in groups.values()), len(groups))
```

预期 `October 41 8 1 82%` 和 `December 0 5`。49 个 completed 仅覆盖非空补丁。归档文件可以复核计数，不能替代原始预测、环境快照和逐题评分日志。

## 复测案例与实验记录

12 月 [Django 12325 补丁](../benchmarks/swebench/results/django__django-12325.diff) 限制只收集显式父链接字段。第一次目标 0/2，第二次 2/2，两次回归均 201/201。另有旧版测试与行为变化的兼容性差异。Sphinx 11510 第三次未收集到测试，仍占一次预算，第四次才通过。详见[逐题分析](../benchmarks/swebench/REPORT.md)。

复评旧补丁前先找回实验目录中的数据和预测快照、manifest、隔离记录、评分日志，再校验封存。若要新生成，按[五题运行说明](../benchmarks/swebench/README.md)准备 Linux、Docker、历史运行器和适配补丁，记录新 run ID。每题最多 30 次尝试，每次最多 80 轮。重新启动同批次要保留原实验目录，否则预算计数会改变。生成可能产生费用。

单独比较框架改动时，固定模型、题集、工具、轮次和预算，逐题对照成功、耗时、输入输出和缓存用量。跨会话记忆需另设连续任务。其他目录的 [C-Eval](../benchmarks/ceval/REPORT.md)、[RGB 和 MultiHop-RAG](../benchmarks/rag/REPORT.md) 使用[本地模型](../benchmarks/local_llm/README.md)，各自评估知识和检索问答，不能作为代码修复成功率。
