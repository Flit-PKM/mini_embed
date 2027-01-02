#!/usr/bin/env bash
# Prod scale corpus: ~4M pairs, 256-token chunks (ROADMAP §Scale).
# Long-running; needs network for HF datasets. Expect tens of GB RAM at train time.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-data/scale}"
MAX_ARTICLES="${MAX_ARTICLES:-400000}"
uv run python -m mini_embed prepare-scale \
  --out "$OUT" \
  --max-articles "$MAX_ARTICLES" \
  --tokenizer-samples 40000 \
  --seed 42
echo "done -> $OUT/prepare_stats.json"
cat "$OUT/prepare_stats.json"