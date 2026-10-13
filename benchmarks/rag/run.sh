#!/usr/bin/env bash
set -euo pipefail
source /home/wangpan/miniconda3/etc/profile.d/conda.sh
conda activate llm
RAG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
if [ "${1:-}" != "--prepared" ]; then
  python "$RAG_DIR/prepare.py"
fi
mkdir -p "$RAG_DIR/outputs"
mapfile -t RAG_GPUS < <(python - <<'PY'
import subprocess
text = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
for line in text.splitlines():
    index, free = map(int,line.split(','))
    if free >= 22000:
        print(index)
PY
)
RAG_GPUS=("${RAG_GPUS[@]:0:2}")
if [ "${#RAG_GPUS[@]}" -eq 0 ]; then
  printf 'No GPU with at least 22000 MiB free memory.\n' >&2
  exit 1
fi
python - "$RAG_DIR" "${RAG_GPUS[@]}" <<'PY'
import json,sys,time
from pathlib import Path
root=Path(sys.argv[1])
(root/'outputs/runtime.json').write_text(json.dumps({'gpu_indices':list(map(int,sys.argv[2:])), 'start_time':time.time()},indent=2)+'\n')
PY
RAG_PIDS=()
for RAG_RANK in "${!RAG_GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${RAG_GPUS[$RAG_RANK]}" python "$RAG_DIR/generate.py" \
    --rank "$RAG_RANK" --world-size "${#RAG_GPUS[@]}" > "$RAG_DIR/outputs/worker_rank$RAG_RANK.log" 2>&1 &
  RAG_PIDS+=("$!")
done
RAG_STATUS=0
for RAG_PID in "${RAG_PIDS[@]}"; do
  if ! wait "$RAG_PID"; then RAG_STATUS=1; fi
done
if [ "$RAG_STATUS" -ne 0 ]; then
  printf 'A generation worker failed; inspect outputs/worker_rank*.log.\n' >&2
  exit "$RAG_STATUS"
fi
python "$RAG_DIR/summarize.py"
