#!/usr/bin/env bash
set -euo pipefail
source /home/wangpan/miniconda3/etc/profile.d/conda.sh
conda activate llm
CEVAL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
python "$CEVAL_DIR/prepare.py"
accelerate launch --multi_gpu --num_processes 3 --num_machines 1 \
  --mixed_precision no --gpu_ids 0,2,3 \
  "$CEVAL_DIR/run.py" run --config "$CEVAL_DIR/run.yaml"
