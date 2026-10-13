"""Use the standard harness with the deployment's exact NF4 loading settings."""
import torch
from transformers import BitsAndBytesConfig
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM
from lm_eval.__main__ import cli_evaluate


@register_model("qwen_nf4")
class QwenNF4(HFLM):
    def _create_model(self, *args, **kwargs):
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        return super()._create_model(*args, **kwargs)


if __name__ == "__main__":
    try:
        cli_evaluate()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
