#!/usr/bin/env bash
# Smoke every Phase 1 grid variant (~seconds each on GPU).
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

for entry in "${PHASE1_GRID_TRAIN[@]}"; do
  IFS='|' read -r name extra <<< "$entry"
  should_run "$name" || continue
  data_dir=$(phase1_grid_data_dir "$extra")
  echo "=== smoke $name (data=$data_dir) ==="
  # shellcheck disable=SC2086
  uv run python -m mini_embed smoke-train --data "$data_dir" --log-level WARNING ${extra}
done
echo "all smokes passed"