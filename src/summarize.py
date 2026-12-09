"""Turn results/*.json into the README table and figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
COL = {"full": "#111827", "lora": "#2563eb", "head": "#9ca3af"}


def label(r: dict) -> str:
    if r["method"] == "full":
        return "Full fine-tuning"
    if r["method"] == "head":
        return "Classifier head only"
    return f"LoRA r={r['rank']} (W_q, W_v)"


def main() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(Path("results").glob("*.json"))]
    runs.sort(key=lambda r: (r["method"] != "full", r["method"] == "head", -(r["rank"] or 0)))
    full = next((r for r in runs if r["method"] == "full"), None)

    print("| Method | Trainable params (encoder) | % of model | Dev accuracy | Gap vs. full FT | Train time | s/step |")
    print("|---|---|---|---|---|---|---|")
    for r in runs:
        enc = r["lora_params"] if r["method"] == "lora" else (r["trainable_params"] if r["method"] == "full" else 0)
        gap = f"{100 * (r['best_val_acc'] - full['best_val_acc']):+.1f} pts" if full and r is not full else "n/a"
        print(f"| {label(r)} | {enc:,} | {100 * enc / r['total_params']:.3f}% | **{100 * r['best_val_acc']:.1f}%** | {gap} "
              f"| {r['train_time_s'] / 60:.0f} min | {r['s_per_step']:.2f} |")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    offsets = {1: (-10, -24), 4: (8, 2), 8: (8, -20)}
    for r in runs:
        if r["method"] == "head":
            ax.axhline(100 * r["best_val_acc"], color=COL["head"], lw=1, ls=":")
            ax.text(2e4, 100 * r["best_val_acc"] + 0.3, f"Frozen encoder, head only: {100 * r['best_val_acc']:.1f}%",
                    color="#6b7280", fontsize=8)
            continue
        x = r["lora_params"] if r["method"] == "lora" else r["trainable_params"]
        ax.scatter(x, 100 * r["best_val_acc"], s=70, color=COL[r["method"]], zorder=3)
        txt = f"LoRA r={r['rank']}" if r["method"] == "lora" else "Full fine-tuning"
        off = offsets.get(r["rank"], (-40, 8)) if r["method"] == "lora" else (-30, -26)
        ax.annotate(txt + "\n" + f"{100 * r['best_val_acc']:.1f}%", (x, 100 * r["best_val_acc"]), xytext=off,
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(1e4, 5e8); ax.set_ylim(79, 94)
    ax.set_xlabel("Trainable encoder parameters (log scale)"); ax.set_ylabel("SST-2 dev accuracy (%)")
    ax.set_title("LoRA matches full fine-tuning with 0.03-0.24% of the parameters")
    if full:
        ax.axhline(100 * full["best_val_acc"], color=COL["full"], lw=0.8, ls="--")
    plt.tight_layout(); plt.savefig("figures/accuracy_vs_params.png", bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for r in runs:
        ax.plot([h["step"] for h in r["history"]], [100 * h["val_acc"] for h in r["history"]], "o-",
                color=COL[r["method"]], alpha=1 if r["method"] != "lora" or r["rank"] == 8 else 0.45, label=label(r))
    ax.set(xlabel="Training step (batch 32)", ylabel="SST-2 dev accuracy (%)", title="Learning curves")
    ax.legend(frameon=False, fontsize=8); plt.tight_layout(); plt.savefig("figures/learning_curves.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
