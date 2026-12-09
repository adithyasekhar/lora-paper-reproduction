"""Run train.py as a Vertex AI custom training job on a GPU (no Docker needed).

The script is packaged and uploaded to Cloud Storage, then run inside Google's prebuilt
PyTorch GPU container; results are written straight back to the bucket via the /gcs mount.

    pip install google-cloud-aiplatform
    python cloud/vertex_job.py --project my-proj --bucket my-bucket --method lora --rank 8
    python cloud/vertex_job.py --project my-proj --bucket my-bucket --method full

A T4 GPU + n1-standard-8 costs about $0.75/hour; a full-data SST-2 run takes about 15 minutes.
New projects have 0 GPU quota: request "Custom model training Nvidia T4 GPUs per region" = 1 first,
or pass --cpu to use a CPU machine instead.
"""
from __future__ import annotations

import argparse

from google.cloud import aiplatform

GPU_IMAGE = "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-3.py310:latest"
CPU_IMAGE = GPU_IMAGE  # the GPU image falls back to CPU when no accelerator is attached


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--bucket", required=True, help="bucket name without gs://")
    ap.add_argument("--region", default="us-central1")
    ap.add_argument("--method", default="lora", choices=["lora", "full", "head"])
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--train-size", type=int, default=0, help="0 = full 67k SST-2 training set")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    aiplatform.init(project=args.project, location=args.region, staging_bucket=f"gs://{args.bucket}")
    run = f"{args.method}" + (f"_r{args.rank}" if args.method == "lora" else "") + "_vertex"
    gpu = {} if args.cpu else {"accelerator_type": "NVIDIA_TESLA_T4", "accelerator_count": 1}
    job = aiplatform.CustomJob.from_local_script(
        display_name=f"lora-repro-{run}".replace("_", "-"),
        script_path="src/train.py",
        container_uri=CPU_IMAGE if args.cpu else GPU_IMAGE,
        requirements=["transformers>=4.44,<5", "peft>=0.12", "datasets>=2.20", "accelerate>=0.33"],
        args=["--method", args.method, "--rank", str(args.rank), "--epochs", str(args.epochs),
              "--train-size", str(args.train_size), "--max-len", "128", "--batch-size", "32",
              "--run-name", run, "--output-dir", f"/gcs/{args.bucket}/lora-repro/results"],
        machine_type="n1-standard-8" if not args.cpu else "n1-standard-16",
        replica_count=1,
        **gpu,
    )
    job.run(sync=True)
    print(f"done: gs://{args.bucket}/lora-repro/results/{run}.json")


if __name__ == "__main__":
    main()
