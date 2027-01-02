# shellcheck shell=bash
# Phase 2 conv-w-sw arch flags (E1 / Phase 1.1 winner on this harness).
PHASE2_CONV_W_SW_ARCH=(
  --conv-stem --rel-pos --pool attn
  --mixer conv --swiglu --dim 384 --n-layers 6
)
PHASE2_BASE_TRAIN=(
  --stage float --seed 42 --epochs 2 --optimizer adamw --weight-decay 0.01
  --batch-size 64 --lr 3e-4 --temperature 0.05
)
PHASE2_BASE_PRETRAIN=(
  --seed 42 --epochs 1 --batch-size 32 --lr 3e-4
  --optimizer adamw --weight-decay 0.01 --eval-every 500
)
SCREEN_ROOT=artifacts/phase2/conv-w-sw/screen