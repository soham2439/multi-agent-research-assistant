"""Supervise assistant tokens only. Save a portable PEFT adapter and training record."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import set_seed

from .model import BASE, DEFAULT_OUTPUT, REVISION, load
from .task import examples


def encode(tokenizer, messages):
    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages)
    if full[: len(prefix)] != prefix or len(prefix) == len(full):
        raise ValueError("Expected a complete assistant turn after the chat prefix")
    if len(full) > 1024:
        raise ValueError("Training examples must fit 1024 tokens")
    labels = [-100] * len(prefix) + full[len(prefix) :]
    return torch.tensor([full]), torch.tensor([labels])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Use the first N examples for a smoke run")
    parser.add_argument("--checkpointing", action="store_true", help="Reduce VRAM on larger models")
    args = parser.parse_args()
    if min(args.epochs, args.accumulate, args.lr) <= 0:
        parser.error("epochs, accumulate and lr must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty. Select a fresh --output path.")
    set_seed(args.seed)
    messages = list(examples("train"))[: args.limit]
    if not messages:
        parser.error("Training set is empty")
    tokenizer, foundation = load(args.base)
    foundation.config.use_cache = False
    foundation = prepare_model_for_kbit_training(
        foundation,
        use_gradient_checkpointing=args.checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # PEFT casts these large, frozen matrices to fp32. Restore fp16 to keep VRAM bounded.
    foundation.get_input_embeddings().half()
    foundation.get_output_embeddings().half()
    model = get_peft_model(
        foundation,
        LoraConfig(
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
        ),
    ).train()
    model.print_trainable_parameters()
    records = [encode(tokenizer, sample) for sample in messages]
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps = math.ceil(len(records) / args.accumulate) * args.epochs
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, steps, eta_min=args.lr * 0.15)
    scaler = torch.amp.GradScaler("cuda", init_scale=128)
    history, step, skipped = [], 0, 0
    start = time.perf_counter()
    for epoch in range(args.epochs):
        random.shuffle(records)
        losses = []
        for offset in range(0, len(records), args.accumulate):
            batch = records[offset : offset + args.accumulate]
            optim.zero_grad(set_to_none=True)
            for ids, labels in batch:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(input_ids=ids.cuda(), labels=labels.cuda()).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Training loss is not finite")
                losses.append(loss.item())
                scaler.scale(loss / len(batch)).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            previous = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() < previous:
                skipped += 1
            else:
                schedule.step()
            step += 1
            if step == 1 or step % 5 == 0 or step == steps:
                print(
                    f"epoch={epoch + 1} step={step}/{steps} loss={sum(losses) / len(losses):.4f} "
                    f"elapsed={time.perf_counter() - start:.1f}s skipped={skipped}",
                    flush=True,
                )
        history.append(sum(losses) / len(losses))
    if skipped == steps:
        raise RuntimeError("Every update overflowed. No adapter saved.")
    # Preserve a portable base model reference when training from the pinned HF snapshot.
    base_id, revision = args.base, REVISION if args.base == BASE else None
    metadata = Path(args.base) / ".cache/huggingface/download/model.safetensors.metadata"
    if metadata.is_file() and metadata.read_text(encoding="utf-8").startswith(REVISION):
        base_id, revision = BASE, REVISION
        model.peft_config["default"].base_model_name_or_path = BASE
    report = {
        "base": base_id,
        "base_revision": revision,
        "quantization": "NF4, double quantization, FP16 compute",
        "seed": args.seed,
        "lr": args.lr,
        "accumulate": args.accumulate,
        "epochs": args.epochs,
        "example_count": len(records),
        "updates": steps - skipped,
        "skipped": skipped,
        "trainable": model.get_nb_trainable_parameters()[0],
        "train_loss_by_epoch": history,
        "gpu": torch.cuda.get_device_name(),
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "train_seconds": round(time.perf_counter() - start, 2),
        "torch": torch.__version__,
        "training_data_sha256": hashlib.sha256(
            json.dumps(messages, sort_keys=True).encode()
        ).hexdigest(),
    }
    model.save_pretrained(str(args.output), safe_serialization=True, save_embedding_layers=False)
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
