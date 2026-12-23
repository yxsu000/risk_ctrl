#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

resolve_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    echo "${PYTHON_BIN}"
    return 0
  fi
  for cand in python python3; do
    if command -v "${cand}" >/dev/null 2>&1; then
      if PYTHONPATH="${PROJECT_ROOT}/src" "${cand}" -c "import mingjing" >/dev/null 2>&1; then
        command -v "${cand}"
        return 0
      fi
    fi
  done
  echo "/opt/anaconda3/envs/risk_ctrl/bin/python"
}

PYTHON_BIN="$(resolve_python)"

cd "${PROJECT_ROOT}"
"${PYTHON_BIN}" eval/run_eval.py \
  --configs \
    eval/configs/e0.yaml \
    eval/configs/e2.yaml \
    eval/configs/e3.yaml \
    eval/configs/e4.yaml \
    eval/configs/e6.yaml \
  --dataset data/eval/eval_v0.1.jsonl \
  --out-dir eval/results/v0.2 \
  --summary-out eval/results/v0.2/metrics.json \
  --preregistration eval/PREREGISTRATION_v0.2.md
