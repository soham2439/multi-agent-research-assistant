"""Run greedy decoding over the fixed held-out split, including individual predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .model import BASE, Generator, default_adapter
from .task import TOKENS, examples, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--adapter", type=Path, default=default_adapter())
    parser.add_argument("--cpu", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="Evaluate without the adapter")
    mode.add_argument(
        "--compare", action="store_true", help="Evaluate with and without LoRA on the same examples"
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.compare and args.report is not None:
        parser.error("--compare writes artifacts/baseline.json and artifacts/evaluation.json")
    generator = Generator(args.base, None if args.baseline else args.adapter, args.cpu)
    evaluate(generator, args)
    if args.compare:
        with generator.model.disable_adapter():
            args.baseline = True
            evaluate(generator, args)


def evaluate(generator, args):
    predictions = []
    totals = Counter()
    for sample in examples("test"):
        candidate, _, _ = generator.generate(sample[:-1], TOKENS)
        metrics = score(candidate, sample)
        predictions.append(
            {
                "input": sample[1]["content"],
                "expected": sample[-1]["content"],
                "prediction": candidate,
                "checks": metrics,
            }
        )
        totals.update(metrics)
        print(len(predictions), candidate, metrics, flush=True)
    report = {
        "adapter": not args.baseline,
        "device": "CPU float32" if args.cpu else "CUDA NF4",
        "count": len(predictions),
        "passing": dict(totals),
        "predictions": predictions,
    }
    output = args.report or Path("artifacts") / (
        "baseline.json" if args.baseline else "evaluation.json"
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{dict(totals)} out of {len(predictions)}. Full predictions in {output}")


if __name__ == "__main__":
    main()
