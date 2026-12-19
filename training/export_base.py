"""Reconstruct the frozen NF4 base as dense weights for vLLM serving."""

import argparse
from pathlib import Path

from .model import BASE, load


def export(base: str, output: Path, *, cpu: bool):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. {output} already exists.")
    # Match the quantization error seen during tuning. The original half-precision
    # weights can shift the tuned model from extracting a result to abstaining.
    tokenizer, model = load(base, quantize=True, nf4_on_cpu=cpu)
    model.dequantize()
    if model.is_quantized or model.config.to_dict().get("quantization_config"):
        raise RuntimeError("The base still requires a quantized loader.")
    output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--output", type=Path, default=Path("artifacts/vllm-base"))
    parser.add_argument("--cpu", action="store_true", help="Use the CPU NF4 kernels for export")
    args = parser.parse_args()
    try:
        export(args.base, args.output, cpu=args.cpu)
    except FileExistsError as error:
        parser.error(str(error))
    print(f"Exported the frozen base to {args.output}. Mount the LoRA adapter separately.")


if __name__ == "__main__":
    main()
