#!/usr/bin/env bash
# E3: harness eval on JEPA pretrain checkpoint only (no contrastive fine-tune).
# Compare to E1 conv-w-sw and E2 jepa-ft. See REPORT_PHASE2.md#why-e3-exists.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA="${DATA:-data}"
CKPT="${CKPT:-artifacts/phase2/conv-w-sw/jepa/best}"
OUT="${OUT:-artifacts/phase2/conv-w-sw/jepa-eval.json}"
E1_EVAL=artifacts/phase1_1/conv-w-sw-eval.json
E2_EVAL=artifacts/phase2/conv-w-sw/jepa-ft-eval.json

if [[ ! -f "$CKPT/config.json" ]] || [[ ! -f "$CKPT/weights.pt" ]]; then
  echo "missing checkpoint: $CKPT (need config.json + weights.pt)" >&2
  echo "pretrain: PRETRAIN_ONLY=1 ./scripts/train_phase2_jepa.sh" >&2
  exit 1
fi

echo "=== E3 eval $CKPT → $OUT ==="
uv run python -m mini_embed eval \
  --ckpt "$CKPT" \
  --data "$DATA" \
  --beir scifact,nfcorpus \
  --device cpu \
  --out "$OUT"

evals=( "$E1_EVAL" "$OUT" )
if [[ -f "$E2_EVAL" ]]; then
  evals=( "$E1_EVAL" "$E2_EVAL" "$OUT" )
fi
echo "=== rank (same harness) ==="
uv run python scripts/accuracy_from_eval.py --same-harness-only "${evals[@]}"