# Local LLM inference environment

Conda environment: `llm` (Python 3.11).
Environment directory: `/media/hd1/wangpan/conda/envs/llm`.
Model and package caches remain on the system disk under `/var/tmp/wangpan-local-llm`.

## Installed language model

Official model: [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B).
Pinned revision: `b968826d9c46dd6066d109eabc6255188de91218`.
Weight directory: `/var/tmp/wangpan-local-llm/models/Qwen3-8B`.
The runner uses local files, NF4 4-bit weights and BF16 computation by default.
It automatically selects the GPU with most free memory unless
`CUDA_VISIBLE_DEVICES` or `--gpu` specifies a card.

```bash
conda activate llm
llm-chat "你好，用中文介绍一下你自己"
llm-chat                        # interactive conversation
llm-chat --gpu 0 "写一个 Python 快速排序"
llm-chat --thinking "证明一个数学命题"
llm-chat --bf16 "你好"          # requires at least 18 GiB free GPU memory
```

Interactive commands: `/exit`, `/quit`, `/clear`.
The runner caps total prompt plus output at 8192 tokens to keep GPU memory usage
manageable; generation defaults to 512 new tokens (`--max-new-tokens` changes it).
The physical GPU index and allocated memory are printed when loading.
Weights are downloaded in BF16 (about 16.4 GB total) and quantized on loading.
All five shards passed SHA256 checks against the official Hugging Face metadata.
A real Chinese generation test passed on GPU 0; allocated model memory was
5.67 GiB in NF4 mode. Test output: `我是一个有帮助的助手，1+1等于2。`
Results: `model-integrity.json`, `model-response.txt`, and `model-load.log`
under `/var/tmp/wangpan-local-llm`.
To resume an interrupted download:

```bash
python benchmarks/local_llm/download_model.py
```

Validated on 2026-10-12 (Asia/Shanghai): Python 3.11.17,
PyTorch 2.7.1+cu118, Transformers 5.19.0, Accelerate 1.15.0,
bitsandbytes 0.50.2. `pip check` passed. All three GPU checks passed
on physical GPU 3; details are in `smoke-result.json`.

## Activate

```bash
conda activate llm
```

The environment sets `HF_HOME`, `TORCH_HOME`, and `PIP_CACHE_DIR` to cache
directories under `/var/tmp/wangpan-local-llm`, keeping downloads off the nearly
full project and home disks. Activation does not select GPUs.

## Verify

```bash
CUDA_VISIBLE_DEVICES=3 python benchmarks/local_llm/smoke.py
python benchmarks/local_llm/verify_model.py
python -m pip check
```

GPU 3 was idle at setup. The smoke check runs FP16 matrix multiplication,
generation with a tiny randomly initialized Llama, and bitsandbytes NF4
inference. It does not download pretrained weights. Check `nvidia-smi` before
loading a large model, since GPUs 0–2 had existing workloads at setup.

For a future model that spans the available cards, explicitly select the GPUs
and load it with Transformers `device_map="auto"` and Accelerate. Model choice,
precision, context length, and currently free memory determine what fits.

## Recreate

```bash
CONDA_PKGS_DIRS=/var/tmp/wangpan-local-llm/conda-pkgs conda create \
  --name llm --override-channels \
  -c conda-forge python=3.11 pip -y
conda activate llm
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r benchmarks/local_llm/requirements.in
conda env config vars set --name llm \
  HF_HOME=/var/tmp/wangpan-local-llm/huggingface \
  TORCH_HOME=/var/tmp/wangpan-local-llm/torch-cache \
  PIP_CACHE_DIR=/var/tmp/wangpan-local-llm/pip-cache
```

Run these repository commands from its root. After installing dependencies, run
`python benchmarks/local_llm/download_model.py`, then
`python benchmarks/local_llm/verify_model.py`. Use
`python benchmarks/local_llm/run_llm.py "你好"` if the server-specific
`llm-chat` wrapper is not installed.

The resolved package versions are recorded in `requirements.lock.txt` after
installation. For an exact rebuild, use the lock file instead of `requirements.in`
in the pip install command. The CUDA 11.8 PyTorch wheel was selected for the existing
NVIDIA 535.183.01 driver; installing another default PyTorch wheel can change
the CUDA requirements.

Official references:
- https://pytorch.org/get-started/previous-versions/
- https://huggingface.co/docs/transformers/installation
- https://huggingface.co/docs/bitsandbytes/installation

## Benchmark environment

The benchmark-specific lock files in `../ceval/` and `../rag/` record the
full environment used for each evaluation. This directory records the local
inference runtime and its setup. Scripts currently use this server’s absolute
model/cache paths; change them when reproducing on another host.
