# Phase 1.1 factorial: fixed stack + three 2-way axes.
# Checkpoints: artifacts/phase1_1/<name>/   Eval JSON: artifacts/phase1_1/<name>-eval.json
#
# Fixed (vs float default): --conv-stem --rel-pos --pool attn
# Axis mixer (vs attention):  conv | linear
# Axis scale (vs 4×256):      default | --dim 384 --n-layers 6 (wide)
# Axis FFN (vs GELU MLP):     --swiglu | --no-ffn

PHASE1_1_DIR=artifacts/phase1_1

PHASE1_1_COMBO_TRAIN=(
  "conv-d-sw|--conv-stem --rel-pos --pool attn --mixer conv --swiglu"
  "conv-d-nf|--conv-stem --rel-pos --pool attn --mixer conv --no-ffn"
  "conv-w-sw|--conv-stem --rel-pos --pool attn --mixer conv --swiglu --dim 384 --n-layers 6"
  "conv-w-nf|--conv-stem --rel-pos --pool attn --mixer conv --no-ffn --dim 384 --n-layers 6"
  "linear-d-sw|--conv-stem --rel-pos --pool attn --mixer linear --swiglu"
  "linear-d-nf|--conv-stem --rel-pos --pool attn --mixer linear --no-ffn"
  "linear-w-sw|--conv-stem --rel-pos --pool attn --mixer linear --swiglu --dim 384 --n-layers 6"
  "linear-w-nf|--conv-stem --rel-pos --pool attn --mixer linear --no-ffn --dim 384 --n-layers 6"
)