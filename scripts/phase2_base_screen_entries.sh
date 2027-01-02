# Phase 2a Base (E1-style) screen: id|extra_train_args
# One knob per row; combine winners into recipe-winner manually or via WIN_* env.
PHASE2_BASE_SCREEN=(
  "ref-e1|SKIP"
  "lr-1e-4|--lr 1e-4"
  "lr-6e-4|--lr 6e-4"
  "temp-0.03|--temperature 0.03"
  "bs64|--batch-size 64"
  "gradcache-512|--batch-size 64 --global-batch-size 512 --cache-chunk-size 64"
  "mix-all|"
  "merge-wiki|--train-sources wikipedia --epochs 1 --init REPLACE_INIT"
  "merge-supervised|--train-sources gooaq,msmarco,nli,stackexchange,quora,nq --epochs 1 --init REPLACE_INIT"
  "finalist-s43|--seed 43"
  "finalist-s44|--seed 44"
)