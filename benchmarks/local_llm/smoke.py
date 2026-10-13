"""Verify local inference and NF4 on the GPUs selected by CUDA_VISIBLE_DEVICES."""
import json
import os
from importlib.metadata import version

import torch
import bitsandbytes as bnb
from transformers import LlamaConfig, LlamaForCausalLM


def main():
    assert torch.cuda.is_available(), "CUDA is unavailable"
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    with torch.inference_mode():
        x = torch.randn(128, 128, device=device, dtype=torch.float16)
        product = x @ x.T
        assert torch.isfinite(product).all()

        config = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=64,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )
        model = LlamaForCausalLM(config).to(device=device, dtype=torch.float16).eval()
        inputs = torch.tensor([[1, 3, 4, 5]], device=device)
        output = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            max_new_tokens=4, min_new_tokens=4, do_sample=False,
        )
        assert output.shape == (1, 8), output.shape

        layer = bnb.nn.Linear4bit(
            64, 32, bias=False, compute_dtype=torch.float16, quant_type="nf4",
        ).to(device)
        quantized_output = layer(torch.randn(2, 64, device=device, dtype=torch.float16))
        assert quantized_output.shape == (2, 32)
        assert torch.isfinite(quantized_output).all()
        assert layer.weight.quant_state is not None
        torch.cuda.synchronize()

    print(json.dumps({
        "status": "PASS",
        "python": __import__("sys").version.split()[0],
        "versions": {p: version(p) for p in (
            "torch", "transformers", "accelerate", "bitsandbytes",
            "huggingface-hub", "safetensors", "openai",
        )},
        "cuda_runtime": torch.version.cuda,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": torch.cuda.get_device_name(0),
        "visible_gpus": torch.cuda.device_count(),
        "checks": ["FP16 matrix multiplication", "tiny Llama generation", "NF4 linear inference"],
        "note": "Synthetic model only; no pretrained weights downloaded.",
    }, indent=2))


if __name__ == "__main__":
    main()
