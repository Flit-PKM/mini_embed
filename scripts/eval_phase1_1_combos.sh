#!/usr/bin/env bash
# CPU BEIR eval for every artifacts/phase1_1/<name>/best.
# Usage: ./scripts/eval_phase1_1_combos.sh [conv-d-sw ...]
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/phase1_1_combo_entries.sh
source scripts/phase1_1_combo_entries.sh

FILTER=("$@")
should_run() {
  local name=$1
  if ((${#FILTER[@]} == 0)); then return 0; fi
  local f
  for f in "${FILTER[@]}"; do [[ "$f" == "$name" ]] && return 0; done
  return 1
}

DATA=data
for entry in "${PHASE1_1_COMBO_TRAIN[@]}"; do
  IFS='|' read -r name _extra <<< "$entry"
  should_run "$name" || continue
  ckpt="${PHASE1_1_DIR}/${name}/best"
  out="${PHASE1_1_DIR}/${name}-eval.json"
  if [[ ! -f "$ckpt/weights.pt" ]]; then
    echo "skip $name (no $ckpt)" >&2
    continue
  fi
  echo "=== eval phase1_1/$name → $out ==="
  uv run python -m mini_embed eval --ckpt "$ckpt" --data "$DATA" --device cpu \
    --beir scifact,nfcorpus --out "$out"
done

shopt -s nullglob
evals=("${PHASE1_1_DIR}"/*-eval.json)
if ((${#evals[@]} == 0)); then
  echo "no eval JSON under ${PHASE1_1_DIR}/" >&2
  exit 1
fi
uv run python scripts/accuracy_from_eval.py --same-harness-only "${evals[@]}"