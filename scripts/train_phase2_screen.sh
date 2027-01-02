#!/usr/bin/env bash
# Phase 2a screening on data/ — one knob per entry (see ROADMAP §2a).
#
# Usage:
#   ./scripts/train_phase2_screen.sh                    # help
#   ./scripts/train_phase2_screen.sh base             # all Base entries
#   ./scripts/train_phase2_screen.sh base lr-1e-4       # one Base entry
#   ./scripts/train_phase2_screen.sh jepa anti-vicreg-accum4
#   ./scripts/train_phase2_screen.sh jepa --phase knobs
#   ./scripts/train_phase2_screen.sh smoke            # arch smoke only
#   ./scripts/train_phase2_screen.sh eval               # harness eval
#   ./scripts/train_phase2_screen.sh rank               # scoreboard
#
# Env:
#   DATA=data  FORCE=1  SKIP_GPU_CHECK=1
#   WIN_LR=1e-4 DEFAULT_LR=3e-4 WIN_TEMP=0.03  (after LR/temp passes)
#   MERGE_INIT=artifacts/phase2/conv-w-sw/screen/base/recipe-winner/best
#   VAL_BEIR_BLEND=0.25  (optional checkpoint save blend)
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/phase2_conv_w_sw_arch.sh
source scripts/phase2_conv_w_sw_arch.sh

DATA="${DATA:-data}"
export DATA

usage() {
  sed -n '3,18p' "$0"
}

TRACK="${1:-}"
shift || true

case "${TRACK:-}" in
  ""|help|-h|--help)
    usage
    exit 0
    ;;
  smoke)
    echo "=== smoke conv-w-sw (train + pretrain) ==="
    uv run python -m mini_embed smoke-train --data "$DATA" --log-level WARNING "${PHASE2_CONV_W_SW_ARCH[@]}"
    uv run python -m mini_embed smoke-pretrain --data "$DATA" --log-level WARNING "${PHASE2_CONV_W_SW_ARCH[@]}"
  ;;
  base|jepa)
    PHASE_FLAG=()
    ENTRY=""
    if [[ "${1:-}" == --phase ]]; then
      PHASE_FLAG=(--phase "$2")
      shift 2
    fi
    ENTRY="${1:-}"
    if [[ -n "$ENTRY" ]]; then
      python3 scripts/phase2_screen_runner.py "$TRACK" "$ENTRY" "${PHASE_FLAG[@]}"
    else
      if [[ "$TRACK" == base ]]; then
        # shellcheck source=scripts/phase2_base_screen_entries.sh
        source scripts/phase2_base_screen_entries.sh
        for entry in "${PHASE2_BASE_SCREEN[@]}"; do
          IFS='|' read -r name _extra <<< "$entry"
          [[ "$name" == ref-e1 ]] && continue
          python3 scripts/phase2_screen_runner.py base "$name"
        done
      else
        mapfile -t JEPA_IDS < <(python3 -c "
import json, pathlib
m = json.loads(pathlib.Path('scripts/phase2_jepa_screen_manifest.json').read_text())
phase = '${PHASE_FLAG[1]:-}'
for e in m['entries']:
    if phase and e.get('phase') != phase:
        continue
    print(e['id'])
")
        for jid in "${JEPA_IDS[@]}"; do
          python3 scripts/phase2_screen_runner.py jepa "$jid" "${PHASE_FLAG[@]}"
        done
      fi
    fi
    ;;
  eval)
    exec ./scripts/eval_phase2_screen.sh "$@"
    ;;
  rank)
    exec ./scripts/phase2_screen_rank.sh "$@"
    ;;
  soup)
    # ./scripts/train_phase2_screen.sh soup PARENT_ID ckpt1 ckpt2 ckpt3
    PARENT="${1:?parent screen id}"
    shift
    OUT="${SCREEN_ROOT}/soup/${PARENT}"
    mkdir -p "$OUT"
    uv run python -m mini_embed average-ckpt --to "$OUT/best" "$@"
    echo "soup -> $OUT/best"
    ;;
  *)
    echo "unknown track: $TRACK" >&2
    usage
    exit 1
    ;;
esac

cat <<EOF

Artifacts: ${SCREEN_ROOT}/base/<id>/ and ${SCREEN_ROOT}/jepa/<id>/
Reference: artifacts/phase1_1/conv-w-sw-eval.json (E1 0.469)

Next:
  ./scripts/train_phase2_screen.sh eval
  ./scripts/train_phase2_screen.sh rank

EOF