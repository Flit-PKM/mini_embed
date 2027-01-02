#!/usr/bin/env bash
# Production-scale train: conv-w-sw on data/scale (~4M pairs @256).
#
# Prereq: ./scripts/prepare_data_scale.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DATA="${DATA:-data/scale}"
OUT="${OUT:-artifacts/prod/conv-w-sw-scale}"
BATCH="${BATCH:-64}"
ARCH=(
  --conv-stem --rel-pos --pool attn
  --mixer conv --swiglu --dim 384 --n-layers 6
)
EPOCHS="${EPOCHS:-2}"
# BEIR during train is slow on CPU; wiki val picks best. BEIR at the end via eval.
VAL_BEIR_BLEND="${VAL_BEIR_BLEND:-0}"
RESUME_FLAG=()
if [[ "${RESUME:-}" == 1 ]]; then
  RESUME_FLAG=(--resume)
fi

if [[ ! -f "$DATA/pairs_train.jsonl" ]]; then
  echo "missing $DATA/pairs_train.jsonl — run ./scripts/prepare_data_scale.sh" >&2
  exit 1
fi

if [[ "${SKIP_GPU_CHECK:-}" != 1 ]]; then
  if pgrep -af 'mini_embed.*(train|pretrain)' >/dev/null 2>&1; then
    echo "another mini_embed train may be running; stop it or SKIP_GPU_CHECK=1" >&2
    exit 1
  fi
fi

echo "=== smoke conv-w-sw @ $(jq -r .max_len "$DATA/manifest.json") batch=$BATCH ==="
uv run python -m mini_embed smoke-train --data "$DATA" --log-level WARNING \
  --batch-size "$BATCH" "${ARCH[@]}"

EXTRA_VAL=()
if [[ "$VAL_BEIR_BLEND" != 0 ]]; then
  EXTRA_VAL=(--val-beir-blend "$VAL_BEIR_BLEND" --val-beir-max-queries 32)
fi

echo "=== train $OUT batch=$BATCH epochs=$EPOCHS ==="
uv run python -m mini_embed train \
  --stage float \
  --data "$DATA" \
  --out "$OUT" \
  --seed 42 \
  --epochs "$EPOCHS" \
  --optimizer adamw \
  --weight-decay 0.01 \
  --batch-size "$BATCH" \
  --lr 1e-4 \
  --temperature 0.05 \
  "${EXTRA_VAL[@]}" \
  --save-step-checkpoints \
  "${RESUME_FLAG[@]}" \
  "${ARCH[@]}"

cat <<EOF

Train finished. Eval on scale harness (CPU):

  uv run python -m mini_embed eval --ckpt $OUT/best --data $DATA --device cpu \\
    --beir scifact,nfcorpus --out ${OUT}-eval.json

Export:

  uv run python -m mini_embed export --from $OUT/best --to dist/flit-embed-v3 \\
    --model-id flit-embed-v3 --model-version 3

EOF
