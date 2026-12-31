#!/usr/bin/env bash
# CPU eval for the linear-w-sw learning-rate check.
# Usage: ./scripts/eval_linear_w_sw_lr_check.sh
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_ROOT=artifacts/phase2/linear-w-sw-lr
DATA=data

shopt -s nullglob
ckpts=("$OUT_ROOT"/lr-*/best)
if ((${#ckpts[@]} == 0)); then
  echo "no checkpoints under $OUT_ROOT" >&2
  exit 1
fi

for ckpt in "${ckpts[@]}"; do
  name=$(basename "$(dirname "$ckpt")")
  out="${OUT_ROOT}/${name}-eval.json"
  if [[ ! -f "$ckpt/weights.pt" ]]; then
    echo "skip $name (no $ckpt/weights.pt)" >&2
    continue
  fi
  echo "=== eval $name → $out ==="
  uv run python -m mini_embed eval --ckpt "$ckpt" --data "$DATA" --device cpu \
    --beir scifact,nfcorpus --out "$out"
done

evals=(
  artifacts/phase1_1/linear-w-sw-eval.json
  artifacts/phase1_1/conv-w-sw-eval.json
  "$OUT_ROOT"/*-eval.json
)
uv run python scripts/accuracy_from_eval.py --same-harness-only "${evals[@]}"
