#!/usr/bin/env bash
# JEPA pretrain for Phase 2 conv-w-sw (E2/E3). Needs data/train_chunks.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${DATA:-data}"
OUT="${OUT:-artifacts/phase2/conv-w-sw/jepa}"
ARCH=(
  --conv-stem --rel-pos --pool attn
  --mixer conv --swiglu --dim 384 --n-layers 6
)
uv run python -m mini_embed pretrain \
  --data "$DATA" \
  --out "$OUT" \
  --seed 42 \
  --epochs 1 \
  --batch-size 32 \
  --lr 3e-4 \
  --optimizer adamw \
  --weight-decay 0.01 \
  --eval-every 500 \
  "${ARCH[@]}"
echo "pretrain best -> $OUT/best"
if [[ "${PRETRAIN_ONLY:-}" == 1 ]]; then
  echo "PRETRAIN_ONLY=1 — skip contrastive fine-tune; run: ./scripts/train_phase2_jepa_ft.sh"
  exit 0
fi
echo "starting E2 contrastive fine-tune -> ${OUT}-ft"
INIT="$OUT/best" OUT="${OUT}-ft" DATA="$DATA" exec "$(dirname "$0")/train_phase2_jepa_ft.sh"