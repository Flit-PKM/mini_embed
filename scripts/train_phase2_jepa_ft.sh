#!/usr/bin/env bash
# E2: JEPA pretrain checkpoint -> contrastive fine-tune (same harness as Phase 1.1).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${DATA:-data}"
INIT="${INIT:-artifacts/phase2/conv-w-sw/jepa/best}"
OUT="${OUT:-artifacts/phase2/conv-w-sw/jepa-ft}"
ARCH=(
  --conv-stem --rel-pos --pool attn
  --mixer conv --swiglu --dim 384 --n-layers 6
)
uv run python -m mini_embed train \
  --stage float \
  --init "$INIT" \
  --data "$DATA" \
  --out "$OUT" \
  --seed 42 \
  --epochs 2 \
  --batch-size 64 \
  --lr 3e-4 \
  --optimizer adamw \
  --weight-decay 0.01 \
  --temperature 0.05 \
  "${ARCH[@]}"