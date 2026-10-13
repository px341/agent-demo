"""Run the downloaded Qwen3-8B locally, using NF4 by default."""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="Omit to enter interactive chat")
    parser.add_argument("--gpu", type=int, help="Physical GPU index; otherwise respect CUDA_VISIBLE_DEVICES or select the GPU with most free memory")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="Use unquantized BF16 weights (requires more memory)")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    elif not os.environ.get("CUDA_VISIBLE_DEVICES"):
        result = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits",
        ], text=True)
        cards = [tuple(map(int, row.split(","))) for row in result.strip().splitlines()]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(max(cards, key=lambda row: row[1])[0])

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextStreamer

    path = Path("/var/tmp/wangpan-local-llm/models/Qwen3-8B")
    if not (path / "model.safetensors.index.json").is_file():
        raise SystemExit(f"Model is not downloaded yet: {path}")
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU available")
    free_bytes, _ = torch.cuda.mem_get_info(0)
    minimum_gib = 18 if args.bf16 else 7
    if free_bytes < minimum_gib * 1024 ** 3:
        raise SystemExit(f"Selected GPU has only {free_bytes / 1024 ** 3:.1f} GiB free; need at least {minimum_gib} GiB for this mode")
    print(f"Loading Qwen3-8B on physical GPU {os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]} ({'BF16' if args.bf16 else 'NF4 4-bit'})", file=sys.stderr, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    kwargs = {"dtype": torch.bfloat16, "device_map": {"": 0}, "local_files_only": True}
    if not args.bf16:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(path, **kwargs).eval()
    print(f"Loaded; GPU memory allocated: {torch.cuda.memory_allocated(0) / 1024 ** 3:.2f} GiB", file=sys.stderr, flush=True)
    history = [{"role": "system", "content": "你是一个有帮助的助手。请优先使用中文回答。"}]

    def reply(prompt):
        history.append({"role": "user", "content": prompt})
        text = tokenizer.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True,
            enable_thinking=args.thinking,
        )
        inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
        if inputs.input_ids.shape[-1] + args.max_new_tokens > 8192:
            history.pop()
            print("当前对话超过 8192 token，请使用 /clear 清空历史。", file=sys.stderr)
            return
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens,
                do_sample=True, temperature=0.6 if args.thinking else 0.7,
                top_p=0.95 if args.thinking else 0.8, top_k=20,
                pad_token_id=tokenizer.eos_token_id,
                streamer=TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
            )
        answer = tokenizer.decode(output[0, inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        # Only final answers are retained, per Qwen's chat-template guidance.
        history.append({"role": "assistant", "content": answer.split("</think>")[-1].strip()})

    if args.prompt is not None:
        reply(args.prompt)
        return
    print("输入 /exit 退出，/clear 清空对话。")
    while True:
        try:
            prompt = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt in {"/exit", "/quit"}:
            break
        if prompt == "/clear":
            del history[1:]
            continue
        if prompt:
            reply(prompt)


if __name__ == "__main__":
    main()
