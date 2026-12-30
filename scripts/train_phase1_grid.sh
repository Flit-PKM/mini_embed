#!/usr/bin/env bash
# Phase 1 grid: data/ harness, 2× AdamW, weighted val checkpoint (default in train).
# Usage: ./scripts/train_phase1_grid.sh
#        ./scripts/train_phase1_grid.sh rope wide   # train only matching artifact names
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/phase1_grid_entries.sh
source scripts/phase1_grid_entries.sh

FILTER=("$@")
should_run() {
  local name=$1
  if ((${#FILTER[@]} == 0)); then return 0; fi
  local f
  for f in "${FILTER[@]}"; do [[ "$f" == "$name" ]] && return 0; done
  return 1
}

BASE=(--stage float --seed 42 --epochs 2 --optimizer adamw --weight-decay 0.01)

for entry in "${PHASE1_GRID_TRAIN[@]}"; do
  IFS='|' read -r name extra <<< "$entry"
  should_run "$name" || continue
  data_dir=$(phase1_grid_data_dir "$extra")
  echo "=== smoke $name (data=$data_dir) ==="
  # shellcheck disable=SC2086
  uv run python -m mini_embed smoke-train --data "$data_dir" --log-level WARNING ${extra}
  echo "=== train artifacts/$name (data=$data_dir) ==="
  # shellcheck disable=SC2086
  uv run python -m mini_embed train "${BASE[@]}" --data "$data_dir" --out "artifacts/$name" ${extra}
done

cat <<'EOF'

Optional ternary-full (after picking a float parent, e.g. convstem):

  STEPS=$(python3 -c "import json; print(int((json.load(open('data/manifest.json'))['counts']['train_pairs']+63)//64))")
  uv run python -m mini_embed train --stage ternary --init artifacts/convstem/best --data data \
    --max-steps "$STEPS" --out artifacts/ternary-full --seed 42

Eval + rank (same harness):

  for d in artifacts/*/; do
    name=$(basename "$d")
    uv run python -m mini_embed eval --ckpt "$d/best" --data data --device cpu \
      --beir scifact,nfcorpus --out "artifacts/${name}-eval.json" || true
  done
  uv run python scripts/accuracy_from_eval.py --same-harness-only artifacts/*-eval.json

EOF