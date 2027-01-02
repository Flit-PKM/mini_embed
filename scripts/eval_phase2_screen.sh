#!/usr/bin/env bash
# CPU harness eval for Phase 2a screen checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/phase2_conv_w_sw_arch.sh
source scripts/phase2_conv_w_sw_arch.sh

DATA="${DATA:-data}"
FILTER=("$@")

should_run() {
  local name=$1
  if ((${#FILTER[@]} == 0)); then return 0; fi
  local f
  for f in "${FILTER[@]}"; do [[ "$f" == "$name" ]] && return 0; done
  return 1
}

eval_ckpt() {
  local name=$1
  local ckpt=$2
  local out=$3
  should_run "$name" || return 0
  if [[ ! -f "$ckpt/weights.pt" ]]; then
    echo "skip $name (no $ckpt)" >&2
    return 0
  fi
  echo "=== eval $name → $out ==="
  uv run python -m mini_embed eval --ckpt "$ckpt" --data "$DATA" --device cpu \
    --beir scifact,nfcorpus --out "$out"
  if [[ "${TOPIC_CHECK:-}" == 1 ]]; then
    uv run python scripts/topic_direction_check.py --ckpt "$ckpt" --data "$DATA" --out "${out%.json}-topic.json"
  fi
}

# shellcheck source=scripts/phase2_base_screen_entries.sh
source scripts/phase2_base_screen_entries.sh
for entry in "${PHASE2_BASE_SCREEN[@]}"; do
  IFS='|' read -r name _ <<< "$entry"
  [[ "$name" == ref-e1 ]] && continue
  eval_ckpt "$name" "${SCREEN_ROOT}/base/${name}/best" "${SCREEN_ROOT}/base/${name}-eval.json"
done

if [[ -d "${SCREEN_ROOT}/jepa" ]]; then
  for ckpt in "${SCREEN_ROOT}"/jepa/*/best; do
    [[ -d "$ckpt" ]] || continue
    name=$(basename "$(dirname "$ckpt")")
    eval_ckpt "$name" "$ckpt" "${SCREEN_ROOT}/jepa/${name}-eval.json"
  done
fi

shopt -s nullglob
evals=("${SCREEN_ROOT}"/base/*-eval.json "${SCREEN_ROOT}"/jepa/*-eval.json)
if ((${#evals[@]})); then
  uv run python scripts/accuracy_from_eval.py --same-harness-only \
    artifacts/phase1_1/conv-w-sw-eval.json "${evals[@]}"
fi