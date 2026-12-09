#!/usr/bin/env bash
# Reproduces every number in the README on a laptop CPU (~2 h). On a GPU, drop --train-size for the full-data run.
set -e
PY=${PY:-python}
COMMON="--train-size 8000 --epochs 2 --output-dir results"
$PY src/train.py --method lora --rank 8 $COMMON
$PY src/train.py --method full $COMMON
$PY src/train.py --method lora --rank 1 $COMMON
$PY src/train.py --method lora --rank 4 $COMMON
$PY src/train.py --method head $COMMON
