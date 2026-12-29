# SWE-bench Verified Mini 五题复测

[逐题报告](REPORT.md) · [全部 15 次尝试](results/summary.json) · [五份原始补丁](results/)

本次选取 2026 年 12 月仍未通过的五题，用 `kimi-k3.2-flash-eco` 和 `reasoning_effort=low` 逐题修复。首轮 0/5，最终五题均由官方评分器判定通过。各题在首次通过后停止。修复期间根据失败原因调整过提示词，这组结果不能代表完整 50 题的首次通过率。

| 目标 | 所需资源 | 是否调用模型 |
|---|---|---|
| [核对仓库里的结果](#核对仓库里的结果) | Git 仓库和 Python 标准库 | 否 |
| [核对原始实验](#核对原始实验) | 保留原始路径和快照的实验目录 | 否 |
| [准备新的实验目录](#准备新的实验目录) | Linux、Git、Docker、数据集和依赖 | 否，可能下载数据、源码和镜像 |
| [运行或继续评测](#运行或继续评测) | 准备好的实验目录及兼容接口配置 | 未通过的题会产生模型请求 |

## 核对仓库里的结果

在仓库根目录执行。校验会检查每题的尝试上限、首次通过位置、补丁 SHA-256 和总请求数。它可以发现提交到仓库的补丁与记录不一致，无法代替原始评分器。

```bash
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

results = Path("benchmarks/swebench/results")
data = json.loads((results / "summary.json").read_bytes())
assert data["model"] == "kimi-k3.2-flash-eco"
assert data["reasoning_effort"] == "low"
assert len(data["attempts"]) == data["resolved"] == 5
runs = calls = 0
for task, rows in data["attempts"].items():
    assert 1 <= len(rows) <= data["attempt_limit_per_task"] == 30
    assert [r["resolved"] for r in rows] == [False] * (len(rows) - 1) + [True]
    patch = (results / (task + ".diff")).read_bytes()
    assert hashlib.sha256(patch).hexdigest() == rows[-1]["patch_sha256"]
    runs += len(rows)
    calls += sum(r["model_calls"] for r in rows)
    print(task, len(rows), rows[-1]["f2p"], rows[-1]["p2p"])
assert runs == data["total_attempts"] == 15
assert calls == data["total_model_calls"] == 383
PY
```

每个补丁针对单独的上游提交。尤其要注意，7748 和 9229 都修改 `sphinx/ext/autodoc/__init__.py`，基准版本不同。请在各自的上游仓库中检查，不能把五份补丁一次性应用在 myagent 仓库中。

| 实例及补丁 | 上游仓库 | 基准提交 |
|---|---|---|
| [django__django-12325](results/django__django-12325.diff) | django/django | `29c126bb349526b5f1cd78facbe9f25906f18563` |
| [sphinx-doc__sphinx-11510](results/sphinx-doc__sphinx-11510.diff) | sphinx-doc/sphinx | `6cb783c0024a873722952a67ebb9f41771c8eb6d` |
| [sphinx-doc__sphinx-7590](results/sphinx-doc__sphinx-7590.diff) | sphinx-doc/sphinx | `2e506c5ab457cba743bb47eb5b8c8eb9dd51d23d` |
| [sphinx-doc__sphinx-7748](results/sphinx-doc__sphinx-7748.diff) | sphinx-doc/sphinx | `9988d5ce267bf0df4791770b469431b1fb00dcdd` |
| [sphinx-doc__sphinx-9229](results/sphinx-doc__sphinx-9229.diff) | sphinx-doc/sphinx | `876fa81e0a038cda466925b85ccf6c5452e0f685` |

例如，先把 `DJANGO_DIR` 设为已检出表中提交的干净 Django 工作区。以下命令只检查可应用性。

```bash
test "$(git -C "$DJANGO_DIR" rev-parse HEAD)" = 29c126bb349526b5f1cd78facbe9f25906f18563 &&
git -C "$DJANGO_DIR" apply --check --whitespace=error "$PWD/benchmarks/swebench/results/django__django-12325.diff"
```

## 核对原始实验

实验机上的原始目录名为 `verified-mini-low-fixes-20261229-2319`。将 `WORK` 设为包含 `run-records/` 的实验根目录。汇总程序会读取快照、请求日志、生成记录和评分结果，不使用密钥，不启动 Docker。

```bash
EXP="${WORK:?请先设置实验根目录}/run-records/verified-mini-low-fixes-20261229-2319"
OUT=$(mktemp -d)
python3 -B benchmarks/swebench/summarize.py "$EXP" --output "$OUT/results" > "$OUT/summary.json"
diff -ru benchmarks/swebench/results "$OUT/results"
```

正常时 `diff` 没有输出。`--output` 需要一个尚不存在的目录，省略时仅打印汇总。程序会逐条检查请求配置与返回模型、运行快照和数据校验和、实际评分补丁及官方结果。保留未收集到测试的失败记录，其测试计数为 `null`。未完成的尝试缺少文件时会停止核验，不能当作通过。

| 相对于 `$EXP` 的位置 | 用途 |
|---|---|
| `selected-ids.txt`、`<instance_id>.isolation.json` | 题目清单、运行镜像及容器隔离检查 |
| `<snapshot>/manifest.json` | 汇总中每次尝试的代码和提示词校验和。原始生成记录含快照绝对路径，核验时需保留。 |
| `runner/.swebench-work/runs/<run>/` | `usage.jsonl`、`trajectory.json`、`candidate.diff`、`predictions.jsonl` 和生成摘要 |
| `runner/logs/run_evaluation/<run>/<model>/<instance_id>/` | 官方 `report.json`、`patch.diff` 和测试输出 |
| `verification/` | 原始实验的独立复现脚本与旧版对照日志，仅保留在实验机上 |

原实验机还可执行 `python "$EXP/verification/check.py" 11510 4`，用第 4 次补丁重放 11510 的独立复现。这需要实验机保留的上游检出、Python 环境与 rootless Docker。其他题的旧版兼容性差异见[逐题报告](REPORT.md)。

## 准备新的实验目录

此节供没有原始运行器的读者使用。复用已有实验时直接跳到[运行或继续评测](#运行或继续评测)，避免重建预算记录。新实验使用当前提示词和上游基准提交，模型输出及评分数据版本可能和历史运行不同。

### 环境与运行器

在 Linux 上使用 Bash、Git、tar、Docker 和独立的 Python 虚拟环境。实验机验证过 Python 3.13、`swebench` 5.0.2、`docker` 7.2.0、`datasets` 5.0.1、`openai` 3.13.0、`python-dotenv` 1.2.3 和 `tiktoken` 0.14.0。运行器使用 Linux 文件锁。镜像和数据文件较大，工作目录应放在仓库外、空间充足的磁盘上。

```bash
python -m pip install swebench==5.0.2 docker==7.2.0 datasets==5.0.1 \
  openai==3.13.0 python-dotenv==1.2.3 tiktoken==0.14.0
```

下面从本仓库的固定历史版本提取六个评测模块，不切换当前分支。设置 `WORK` 为本机实验根目录，按需将 `DOCKER_HOST` 指向实际的 Docker socket。后续命令在同一个 Bash 会话中运行。

```bash
set -euo pipefail
umask 077
REPO="$PWD"
PY=$(command -v python)
WORK="${WORK:-$HOME/swebench}"
export DOCKER_HOST="${DOCKER_HOST:-unix:///var/run/docker.sock}"
docker info >/dev/null
mkdir -p "$WORK/run-records" "$WORK/tmp/data-gym-cache"
EXP=$(mktemp -d "$WORK/run-records/mini-low-XXXXXXXX")
mkdir -p "$EXP/runner" "$EXP/tmp"
printf 'EXP=%s\n' "$EXP"

REF=8bbc5376508ee5654370b6ecf8ef9bde04747865
git cat-file -e "$REF^{commit}" 2>/dev/null || git fetch --no-tags origin refs/heads/mutil-agent
git archive HEAD myagent | tar -x -C "$EXP/runner"
git archive "$REF" myagent/{benchmark_checks,benchmark_container,sandbox_runner,swebench,swebench_eval,swebench_mini}.py | tar -x -C "$EXP/runner"
git -C "$EXP/runner" apply "$REPO/benchmarks/swebench/runner-compat.patch"
"$PY" -B benchmarks/swebench/stage.py "$EXP/runner" "$EXP/check"
"$PY" -B -c 'import json; print(*json.load(open("benchmarks/swebench/results/summary.json"))["attempts"], sep="\n")' > "$EXP/selected-ids.txt"
```

[runner-compat.patch](runner-compat.patch) 只给上述固定版本使用，负责把历史运行器接到当前主循环。原实验机已经有适配后的六个模块，不能重复应用。该版本按基准提交从上游获取代码，原实验使用本地 Git 缓存。请记下打印的 `EXP` 路径，之后每次继续评测都要使用它。

### 数据与隔离检查

准备阶段会访问数据源，按需拉取官方镜像和上游源码。若已有数据，可在 `prepare` 后同时传入 `--mini-source` 和 `--verified-source`，使用对应的 JSON 数组或 JSONL 文件。Mini 数据集为 `MariusHobbhahn/swe-bench-verified-mini`，版本 `b316c349947c29963fce3f4a65967c9807a4b673`。评分元数据来自 `SWE-bench/SWE-bench_Verified`。

```bash
(
  cd "$EXP/runner"
  "$PY" -B -m myagent.swebench_mini prepare
  while IFS= read -r id; do
    "$PY" -B -m myagent.swebench_mini prepare-environments --instance-id "$id"
    "$PY" -B -m myagent.swebench_mini isolation-check --instance-id "$id"
    cp .swebench-work/data/generation-environments.isolation.json "$EXP/$id.isolation.json"
  done < "$EXP/selected-ids.txt"
)
```

生成与评分使用分开的文件。生成数据只包含公开题面、仓库、基准提交和实例编号。运行器检查 `base_commit` 与运行镜像，给模型提供无网络、无宿主目录挂载的容器。模型生成的补丁封存后，再由独立进程调用官方评分器。请勿将 `.swebench-work`、原始轨迹、接口凭据或评分数据加入 Git。

## 运行或继续评测

**以下命令可能产生费用。** 在仓库根目录的 `.env.llm` 中设置 `DEEPSEEK_API_KEY`、`DEEPSEEK_API_BASE` 和 `DEEPSEEK_MODEL=kimi-k3.2-flash-eco`。使用支持该模型及 `reasoning_effort` 的 HTTPS 兼容接口。批量入口直接读取配置文件。将 `EXP` 设为准备好的实验目录，确保当前 Python 环境和 `DOCKER_HOST` 与准备阶段一致。

```bash
mapfile -t CASES < "$EXP/selected-ids.txt"
python -B benchmarks/swebench/batch.py "$EXP" "${CASES[@]}" --attempts 1
```

- 只跑单题时，把 `"${CASES[@]}"` 换成上表中的一个实例编号。`--attempts 1` 表示每道尚未通过的题本次最多增加一次尝试。通过的题自动跳过，原实验的五道题都已通过。
- [batch.py](batch.py) 按实例加锁。[run_low.py](run_low.py) 在首次模型请求前创建独立目录，同一实验中每题累计最多 30 次。异常中断也会占用已创建的次数。继续评测必须沿用同一个 `EXP`，新建目录会获得独立计数。
- 每次尝试最多 80 个主循环轮次。复核占用原有轮次，工具调用与模型请求分别计数。单次请求超时上限 180 秒，生成阶段时间预算 1,800 秒，SDK 自动重试为 0。脚本检查每次调用的模型和 `low` 参数。
- [stage.py](stage.py) 在每次启动时复制当前 Agent、六个运行器模块、[修复提示](repair.md)和[复核提示](review.md)。[adapter.patch](adapter.patch) 仅用于生成快照，接入复核提示，启用 Bash 管道错误反馈并保留长输出首尾。
- 生成或评分进程异常退出时，该题停止，其他题可继续。正常运行结束也可能有未通过的题，是否解决以官方 `resolved_ids` 和逐题 `report.json` 为准。

复测完成后又补充了整批已通过时直接退出的检查，并禁止用额外请求体覆盖模型参数。这些保护逻辑做了离线验证。归档快照和评分通过的补丁没有改动。
