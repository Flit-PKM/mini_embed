#!/usr/bin/env bash
# Learning-rate check for linear-w-sw. Baseline 3e-4 is artifacts/phase1_1/linear-w-sw.
# Usage: ./scripts/train_linear_w_sw_lr_check.sh
#        ./scripts/train_linear_w_sw_lr_check.sh 1e-4
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=data
OUT_ROOT=artifacts/phase2/linear-w-sw-lr
ARCH=(--conv-stem --rel-pos --pool attn --mixer linear --swiglu --dim 384 --n-layers 6)
BASE=(--stage float --seed 42 --epochs 2 --optimizer adamw --weight-decay 0.01)

RATES=("$@")
if ((${#RATES[@]} == 0)); then
  RATES=(1e-4 6e-4)
fi

mkdir -p "$OUT_ROOT"
echo "=== smoke linear-w-sw ==="
uv run python -m mini_embed smoke-train --data "$DATA" --log-level WARNING "${ARCH[@]}"

for lr in "${RATES[@]}"; do
  tag=${lr//./p}
  out="${OUT_ROOT}/lr-${tag}"
  echo "=== train $out lr=$lr ==="
  uv run python -m mini_embed train "${BASE[@]}" --lr "$lr" --data "$DATA" --out "$out" "${ARCH[@]}"
done

cat <<EOF

Eval + compare with the 3e-4 baseline and conv-w-sw:

  ./scripts/eval_linear_w_sw_lr_check.sh

EOF
