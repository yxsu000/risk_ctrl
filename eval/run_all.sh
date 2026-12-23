#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/risk_ctrl/bin/python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" eval/run_eval.py \
  --configs \
    eval/configs/e0.yaml \
    eval/configs/e2.yaml \
    eval/configs/e4.yaml \
    eval/configs/e6.yaml \
  --dataset data/eval/eval_v0.1.jsonl \
  --out-dir eval/results \
  --summary-out eval/results/metrics.json
