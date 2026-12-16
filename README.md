# Reproducing LoRA: Low-Rank Adaptation of Large Language Models

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers%20%2B%20PEFT-FFD21E?logo=huggingface&logoColor=black)
![Vertex AI](https://img.shields.io/badge/Google%20Cloud-Vertex%20AI%20launcher-4285F4?logo=googlecloud&logoColor=white)
![Paper](https://img.shields.io/badge/paper-ICLR%202022-b31b1b)

An independent reproduction of the central claim of
**[Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022](https://arxiv.org/abs/2106.09685)**:

> Freeze the pre-trained weights, learn only a low-rank update `ΔW = B·A` (rank *r*) in the attention
> projections, and you match full fine-tuning while training a tiny fraction of the parameters.

LoRA is now the default way to adapt large language models cheaply. This repo tests the claim from scratch
with RoBERTa-base on the GLUE SST-2 sentiment task, the same model and task as the paper's Table 2.

## Result: the claim holds

![Accuracy vs. trainable parameters](figures/accuracy_vs_params.png)

| Method (RoBERTa-base, SST-2 dev) | Trainable encoder params | % of model | Dev accuracy | vs. full fine-tuning |
|---|---|---|---|---|
| Full fine-tuning | 124,647,170 | 100% | **92.3%** | n/a |
| **LoRA r=8** (W_q, W_v): the paper's setting | **294,912** | **0.235%** | **91.7%** | -0.6 pts |
| LoRA r=4 (W_q, W_v) | 147,456 | 0.118% | **92.5%** | +0.2 pts |
| LoRA r=1 (W_q, W_v) | 36,864 | 0.029% | **91.5%** | -0.8 pts |
| Frozen encoder, train classifier head only | 0 | 0% | 80.0% | -12.3 pts |

All runs also train the 592k-parameter classification head; it is excluded from the encoder count, as in
the paper.

**Takeaways**

1. **LoRA ≈ full fine-tuning.** Every LoRA variant is within one point of full fine-tuning while training
   **400x to 3,400x fewer encoder parameters**. The paper's own RoBERTa-base numbers (94.8 full vs. 95.1 LoRA)
   show the same parity.
2. **The adapters do the work.** Freezing the encoder and training only the head loses 12 points, so the
   ~37k-295k LoRA weights account for nearly all of the gain.
3. **Very low rank is enough.** Even r=1 is competitive, matching the paper's finding (Section 7) that the
   weight update has a very low "intrinsic rank".
4. **Statistical honesty.** SST-2 dev has 872 sentences, so the 95% confidence interval on each accuracy is
   about ±1.8 points. The differences *between* LoRA and full fine-tuning are within noise. That is exactly the
   claim being tested (parity), but don't read the r=4 > full result as LoRA being "better".

![Learning curves](figures/learning_curves.png)

## Setup and deviations from the paper

| | Paper (Table 2 / Appendix D) | This reproduction |
|---|---|---|
| Model | RoBERTa-base (125M) | RoBERTa-base (125M) |
| LoRA placement | W_q, W_v; r=8, α=8 | W_q, W_v; r ∈ {1, 4, 8}, α=r |
| Training data | Full SST-2 (67k), 60 epochs | **8,000-sentence random subset, 2 epochs** |
| Max sequence length | 512 | 64 (SST-2 sentences are short) |
| LR / batch | 5e-4 / 16 | 5e-4 (LoRA), 2e-5 (full) / 32; linear schedule, 6% warmup |
| Hardware | NVIDIA GPUs | **Laptop CPU** (8 threads); a Vertex AI GPU launcher is included |
| Seeds | median of 5 | 1 (seed 42) |

The smaller budget explains the gap to the paper's absolute numbers (about 92% vs. about 95%). The *relative*
comparison, which is what the claim is about, uses an identical budget for every method.

## How LoRA works (the PEFT config)

```python
from peft import LoraConfig, TaskType, get_peft_model
cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=8, lora_dropout=0.1,
                 target_modules=["query", "value"])   # W_q and W_v in every attention layer
model = get_peft_model(AutoModelForSequenceClassification.from_pretrained("roberta-base", num_labels=2), cfg)
# W' = W0 + (alpha / r) * B @ A, with W0 frozen, A ~ N(0, s^2), B = 0 at init -> training starts from the base model
```

For each of the 12 layers × 2 projections: `A ∈ R^{8×768}`, `B ∈ R^{768×8}` → 12 × 2 × 2 × 768 × 8 =
**294,912** parameters, matching the paper's "0.3M".

## Run it

```bash
pip install -r requirements.txt
./run_experiments.sh            # all 5 runs on CPU (~2 h); writes results/*.json
python src/summarize.py         # table + figures

# single runs
python src/train.py --method lora --rank 8
python src/train.py --method full
python src/train.py --method lora --rank 8 --train-size 0 --epochs 3   # full data (use a GPU)
```

### Full-data run on Google Cloud Vertex AI

`cloud/vertex_job.py` packages `src/train.py`, uploads it, and runs it on a T4 GPU in Google's prebuilt
PyTorch container (no Docker needed). Results are written back to Cloud Storage.

```bash
gcloud auth application-default login
python cloud/vertex_job.py --project YOUR_PROJECT --bucket YOUR_BUCKET --method lora --rank 8
python cloud/vertex_job.py --project YOUR_PROJECT --bucket YOUR_BUCKET --method full
```

About $0.75/hour, and each full-data run takes under 30 minutes. **Status:** the launcher is included but has
not been run yet. It needs a billing-enabled Google Cloud project and a T4 GPU quota increase, and every number
in this README comes from the CPU runs above.

## Repository layout

```
src/train.py          one script for full / LoRA / head-only fine-tuning (CPU, GPU or Vertex AI)
src/summarize.py      results/*.json -> README table and figures
run_experiments.sh    exact commands behind every number above
results/              raw metrics and learning curves for each run (JSON)
cloud/vertex_job.py   Vertex AI custom-job launcher
```

## Citation

```bibtex
@inproceedings{hu2022lora,
  title     = {LoRA: Low-Rank Adaptation of Large Language Models},
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle = {International Conference on Learning Representations},
  year      = {2022}
}
```
