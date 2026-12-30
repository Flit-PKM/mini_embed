#!/usr/bin/env bash
# CPU BEIR eval for every artifacts/<name>/best from the Phase 1 grid.
set -euo pipefail
cd "$(dirname "$0")/.."

for ckpt in artifacts/*/best; do
  [[ -f "$ckpt" ]] || continue
  name=$(basename "$(dirname "$ckpt")")
  out="artifacts/${name}-eval.json"
  echo "=== eval $name → $out ==="
  uv run python -m mini_embed eval --ckpt "$ckpt" --data data --device cpu \
    --beir scifact,nfcorpus --out "$out"
done

uv run python scripts/accuracy_from_eval.py --same-harness-only artifacts/*-eval.json