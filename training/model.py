"""Load a frozen NF4 base model or attach a previously trained adapter."""

from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_OUTPUT = Path("artifacts/adapter")
BUNDLED = Path(__file__).resolve().parent / "adapter"


def default_adapter() -> Path:
    if (DEFAULT_OUTPUT / "adapter_model.safetensors").is_file():
        return DEFAULT_OUTPUT
    return BUNDLED


def load(base: str, *, quantize: bool = True, nf4_on_cpu: bool = False, cpu_bf16: bool = False):
    if cpu_bf16 and quantize:
        raise ValueError("CPU bfloat16 serving needs a dense base. Disable NF4 loading.")
    revision = REVISION if base == BASE else None
    # Keep the Qwen tokenizer used in training, including for local exports.
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, fix_mistral_regex=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    if quantize and not nf4_on_cpu and not torch.cuda.is_available():
        raise RuntimeError("4-bit mode requires CUDA. For CPU inference use --cpu.")
    options = {}
    if quantize:
        options.update(
            device_map={"": "cpu" if nf4_on_cpu else torch.cuda.current_device()},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            ),
        )
    dense_dtype = torch.bfloat16 if cpu_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base,
        revision=revision,
        use_safetensors=True,
        dtype=torch.float16 if quantize else dense_dtype,
        **options,
    )
    return tokenizer, model


class Generator:
    def __init__(self, base: str, adapter: Path | None, cpu: bool, *, cpu_bf16: bool = False):
        if adapter and not (adapter / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(
                f"No trained adapter at {adapter}. Run python -m training.train."
            )
        self.tokenizer, model = load(base, quantize=not cpu, cpu_bf16=cpu_bf16)
        self.model = (PeftModel.from_pretrained(model, str(adapter)) if adapter else model).eval()

    @torch.inference_mode()
    def generate(self, messages: list[dict], budget: int):
        token_ids = self.tokenizer.apply_chat_template(
            messages,
            return_tensors="pt",
            add_generation_prompt=True,
        ).to(self.model.device)
        if token_ids.shape[1] + budget > 4096:
            raise ValueError("Prompt plus generation limit must fit 4096 tokens")
        output = self.model.generate(
            input_ids=token_ids,
            attention_mask=torch.ones_like(token_ids),
            do_sample=False,
            max_new_tokens=budget,
            pad_token_id=self.tokenizer.pad_token_id,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
        )[0, token_ids.shape[1] :]
        return (
            self.tokenizer.decode(output, skip_special_tokens=True).strip(),
            token_ids.shape[1],
            len(output),
        )
