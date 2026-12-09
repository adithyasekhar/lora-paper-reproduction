"""Reproduce the core claim of LoRA (Hu et al., ICLR 2022) on GLUE SST-2.

Claim under test: fine-tuning only low-rank update matrices injected into the
attention projections (W_q, W_v) matches full fine-tuning accuracy while
training ~0.2-0.3% of the parameters.

Runs on CPU, a single GPU, or as a Vertex AI custom job (see cloud/).

Example:
    python src/train.py --method lora --rank 8 --targets query,value
    python src/train.py --method full
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--method", choices=["full", "lora", "head"], default="lora",
                   help="full = all weights; lora = LoRA adapters + classifier head; "
                        "head = frozen encoder, classifier head only (baseline)")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default: = rank, as in the paper)")
    p.add_argument("--targets", default="query,value", help="comma-separated module names for LoRA")
    p.add_argument("--train-size", type=int, default=0, help="subsample training set (0 = all 67,349)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: 5e-4 for lora/head, 2e-5 for full")
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=0, help="stop early (for smoke tests / timing)")
    p.add_argument("--output-dir", default=os.environ.get("AIP_MODEL_DIR", "results"))
    p.add_argument("--run-name", default=None)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def build_model(args):
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    if args.method == "full":
        return model, None
    if args.method == "head":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("classifier")
        return model, None
    from peft import LoraConfig, TaskType, get_peft_model

    cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.rank,
        lora_alpha=args.alpha or args.rank,
        lora_dropout=0.1,
        target_modules=args.targets.split(","),
    )
    model = get_peft_model(model, cfg)
    adapter_params = sum(p.numel() for n, p in model.named_parameters() if "lora_" in n)
    return model, adapter_params


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
        correct += (logits.argmax(-1) == batch["labels"]).sum().item()
        n += batch["labels"].numel()
    model.train()
    return correct / n


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    lr = args.lr or (2e-5 if args.method == "full" else 5e-4)
    run_name = args.run_name or (
        f"{args.method}" + (f"_r{args.rank}_{args.targets.replace(',', '-')}" if args.method == "lora" else "")
        + (f"_n{args.train_size}" if args.train_size else "")
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{run_name}] device={device} lr={lr}")

    tok = AutoTokenizer.from_pretrained(args.model)
    ds = load_dataset("nyu-mll/glue", "sst2")
    train = ds["train"].shuffle(seed=args.seed)
    if args.train_size:
        train = train.select(range(args.train_size))
    val = ds["validation"]  # GLUE test labels are hidden; the paper also reports dev-set accuracy

    def tokenize(b):
        return tok(b["sentence"], truncation=True, max_length=args.max_len)

    cols = ["sentence", "idx"]
    train = train.map(tokenize, batched=True, remove_columns=cols).rename_column("label", "labels")
    val = val.map(tokenize, batched=True, remove_columns=cols).rename_column("label", "labels")
    collate = DataCollatorWithPadding(tok)
    train_dl = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_dl = DataLoader(val, batch_size=128, collate_fn=collate)

    model, adapter_params = build_model(args)
    model.to(device)
    trainable, total = count_params(model)
    print(f"trainable={trainable:,} / total={total:,} ({100 * trainable / total:.3f}%)"
          + (f"  lora-only={adapter_params:,}" if adapter_params else ""))

    steps = int(len(train_dl) * args.epochs)
    if args.max_steps:
        steps = min(steps, args.max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup_ratio * steps), steps)

    base_acc = evaluate(model, val_dl, device) if args.max_steps == 0 else float("nan")
    history, step, t0 = [], 0, time.time()
    model.train()
    eval_every = max(steps // 4, 1)
    while step < steps:
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss={loss.item():.4f} {(time.time() - t0) / step:.2f}s/step", flush=True)
            if step % eval_every == 0 or step == steps:
                if args.max_steps == 0:
                    acc = evaluate(model, val_dl, device)
                    history.append({"step": step, "val_acc": acc, "elapsed_s": round(time.time() - t0, 1)})
                    print(f"  eval step {step}: val_acc={acc:.4f}", flush=True)
            if step >= steps:
                break
    train_time = time.time() - t0

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "run": run_name, "model": args.model, "method": args.method,
        "rank": args.rank if args.method == "lora" else None,
        "targets": args.targets if args.method == "lora" else None,
        "train_size": len(train), "epochs": args.epochs, "steps": steps, "lr": lr,
        "trainable_params": trainable, "total_params": total,
        "lora_params": adapter_params,
        "trainable_pct": round(100 * trainable / total, 4),
        "val_acc_before": base_acc,
        "val_acc": history[-1]["val_acc"] if history else None,
        "best_val_acc": max(h["val_acc"] for h in history) if history else None,
        "history": history, "train_time_s": round(train_time, 1),
        "s_per_step": round(train_time / max(step, 1), 3), "device": str(device),
    }
    (out / f"{run_name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
