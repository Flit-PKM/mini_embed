#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/phase2_conv_w_sw_arch.sh

shopt -s nullglob
evals=(artifacts/phase1_1/conv-w-sw-eval.json "${SCREEN_ROOT}"/base/*-eval.json "${SCREEN_ROOT}"/jepa/*-eval.json)
if ((${#evals[@]} < 2)); then
  echo "run ./scripts/train_phase2_screen.sh eval first" >&2
  exit 1
fi
uv run python scripts/accuracy_from_eval.py --same-harness-only "${evals[@]}"