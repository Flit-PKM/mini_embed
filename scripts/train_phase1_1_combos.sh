#!/usr/bin/env bash
# Phase 1.1 factorial (8 runs) under artifacts/phase1_1/.
# Usage: ./scripts/train_phase1_1_combos.sh
#        ./scripts/train_phase1_1_combos.sh linear-w-sw   # subset by name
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

mkdir -p "$PHASE1_1_DIR"
DATA=data
BASE=(--stage float --seed 42 --epochs 2 --optimizer adamw --weight-decay 0.01)

for entry in "${PHASE1_1_COMBO_TRAIN[@]}"; do
  IFS='|' read -r name extra <<< "$entry"
  should_run "$name" || continue
  out="${PHASE1_1_DIR}/${name}"
  echo "=== smoke phase1_1/$name ==="
  # shellcheck disable=SC2086
  uv run python -m mini_embed smoke-train --data "$DATA" --log-level WARNING ${extra}
  echo "=== train $out ==="
  # shellcheck disable=SC2086
  uv run python -m mini_embed train "${BASE[@]}" --data "$DATA" --out "$out" ${extra}
done

cat <<EOF

Eval + rank (CPU):

  ./scripts/eval_phase1_1_combos.sh
  uv run python scripts/accuracy_from_eval.py --same-harness-only ${PHASE1_1_DIR}/*-eval.json

Compare to float (0.430) and Phase 1 singles in REPORT_PHASE1.md.

EOF