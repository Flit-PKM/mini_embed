# Phase 1 grid: name|extra_train_args (source from train/smoke scripts)
PHASE1_GRID_TRAIN=(
  "float|"
  "float-nosphere|--no-sphere"
  "relpos|--rel-pos"
  "rope|--rope"
  "alibi|--alibi"
  "conv|--mixer conv"
  "conv-k5|--mixer conv --conv-kernel 5"
  "linear|--mixer linear"
  "convstem|--conv-stem"
  "loops2|--n-loops 2"
  "wide|--dim 384 --n-layers 6"
  "asymmetric|--asymmetric"
  "sparse|--sparse"
  "matryoshka|--matryoshka"
  "hash|--mixer hash"
  "shallow|--n-layers 2"
  "narrow|--dim 128"
  "ffn-512|--ffn-dim 512"
  "heads-8|--n-heads 8"
  "swiglu|--swiglu"
  "no-ffn|--no-ffn"
  "pool-cls|--pool cls"
  "pool-max|--pool max"
  "pool-first-last|--pool first_last"
  "pool-attn|--pool attn"
  "float-temp07|--temperature 0.07"
  "float-bs256|--batch-size 256"
  "float-no-rare|--data data/no-rare"
  "float-queue|--queue-size 4096"
)

phase1_grid_data_dir() {
  local extra=$1
  local data_dir=data
  if [[ "$extra" == *"--data"* ]]; then
    # shellcheck disable=SC2206
    local _parts=($extra)
    local i
    for ((i = 0; i < ${#_parts[@]}; i++)); do
      if [[ "${_parts[i]}" == "--data" ]]; then
        data_dir="${_parts[$((i + 1))]}"
        break
      fi
    done
  fi
  printf '%s' "$data_dir"
}