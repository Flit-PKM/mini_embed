#!/usr/bin/env bash
# Smoke all Phase 1.1 factorial combos (~seconds each on GPU).
# Usage: ./scripts/smoke_phase1_1_combos.sh [conv-d-sw ...]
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
  IFS='|' read -r name extra <<< "$entry"
  should_run "$name" || continue
  echo "=== smoke phase1_1/$name ==="
  # shellcheck disable=SC2086
  uv run python -m mini_embed smoke-train --data "$DATA" --log-level WARNING ${extra}
done
echo "all phase1_1 smokes passed"