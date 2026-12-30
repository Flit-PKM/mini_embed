#!/usr/bin/env bash
# Local shift-left: check.sh then Phase 1 GPU smokes on data/ (needs prepare).
set -euo pipefail
cd "$(dirname "$0")/.."
./scripts/check.sh
if [[ ! -f data/tokenizer.json ]]; then
  echo "preflight: skip GPU grid smoke (no data/tokenizer.json); run: uv run python -m mini_embed prepare"
  exit 0
fi
./scripts/smoke_phase1_grid.sh
echo "preflight ok"