# Runbook

[PHASES.md](PHASES.md) · [REPORT_PHASE1.md](REPORT_PHASE1.md) · [REPORT_PHASE2.md](REPORT_PHASE2.md) · [SCALE.md](SCALE.md)

## Setup

```bash
uv sync --extra dev
```

GPU for training; ship rankings use `eval --device cpu`. Latency in eval reports is always CPU.

## Local shift-left (no CI)

```bash
./scripts/check.sh          # ruff + pytest (~10s; includes CPU smoke per grid arch)
./scripts/preflight.sh      # check.sh + smoke_phase1_grid.sh on data/ when prepared
```

Before a long grid: `preflight.sh` or at least `check.sh`. `train_phase1_grid.sh` still runs a GPU smoke before each train.

Optional shell aliases:

```bash
alias me-check='cd ~/programming/mini_embed && ./scripts/check.sh'
alias me-preflight='cd ~/programming/mini_embed && ./scripts/preflight.sh'
```

Ternary path smoke: `uv run python -m mini_embed smoke-train --stage ternary --init artifacts/float/best --data data`

## Prepare

```bash
uv run python -m mini_embed prepare --max-articles 100000    # → data/ (Phase 1 harness)
uv run python -m mini_embed prepare --max-articles 200000 --max-len 256 --out data/prod-len256
```

Train and eval must use the same `--data`.

## Train — Phase 1 (full grid)

One script trains all single-flag runs on `data/` (**2 epochs**, **AdamW** `wd=0.01`, weighted val checkpoint on title+rare):

```bash
./scripts/smoke_phase1_grid.sh   # optional: verify all architectures first (~1 min)
./scripts/train_phase1_grid.sh
# subset: ./scripts/train_phase1_grid.sh convstem rope swiglu
```

Each train run is preceded by `smoke-train` (2 steps, same flags) to catch arch/device bugs early.

Manual baseline (same recipe):

```bash
uv run python -m mini_embed train --stage float --data data --seed 42 --epochs 2 \
  --optimizer adamw --weight-decay 0.01 --out artifacts/float
```

Pair training treats the other passages in the batch as wrong answers, except passages that share a **group id** with the query’s positive. Wikipedia rows use `article`. Later rows can set `group` (or `group_id`). If neither is present, the group is a hash of the positive text, so identical positives still match. `--queue-size` defaults to **0**. If you turn the queue on, a queued passage from the same group is also skipped. GradCache (`--global-batch-size`) uses the same loss, including the queue and group masking, while encoding the large batch in smaller chunks.

### Measured grid (historical)

See [REPORT_PHASE1.md](REPORT_PHASE1.md) ranking: `convstem`, `relpos`, `wide`, `hash`, etc.

```bash
uv run python -m mini_embed train --stage float --conv-stem --out artifacts/convstem --seed 42
uv run python -m mini_embed train --stage float --dim 384 --n-layers 6 --out artifacts/wide --seed 42
```

After the grid finishes:

```bash
./scripts/eval_phase1_grid.sh
```

### Additional Phase 1 building blocks (manual one-offs)

```bash
uv run python -m mini_embed train --stage float --rope --out artifacts/rope --seed 42
uv run python -m mini_embed train --stage float --alibi --out artifacts/alibi --seed 42
uv run python -m mini_embed train --stage float --pool cls --out artifacts/pool-cls --seed 42
uv run python -m mini_embed train --stage float --pool max --out artifacts/pool-max --seed 42
uv run python -m mini_embed train --stage float --pool first_last --out artifacts/pool-first-last --seed 42
uv run python -m mini_embed train --stage float --pool attn --out artifacts/pool-attn --seed 42
uv run python -m mini_embed train --stage float --swiglu --out artifacts/swiglu --seed 42
uv run python -m mini_embed train --stage float --no-ffn --out artifacts/no-ffn --seed 42
uv run python -m mini_embed train --stage float --mixer conv --conv-kernel 5 --out artifacts/conv-k5 --seed 42
uv run python -m mini_embed train --stage float --n-layers 2 --out artifacts/shallow --seed 42
uv run python -m mini_embed train --stage float --dim 128 --out artifacts/narrow --seed 42
uv run python -m mini_embed train --stage float --ffn-dim 512 --out artifacts/ffn-512 --seed 42
uv run python -m mini_embed train --stage float --n-heads 8 --out artifacts/heads-8 --seed 42
uv run python -m mini_embed train --stage float --temperature 0.07 --out artifacts/float-temp07 --seed 42
```

Ternary and recipe ablations: `--stage ternary --init artifacts/float/best`, `--optimizer adamw`, `--batch-size 256`, etc.

## Train — Phase 1.1 combinations (`data/`, 2 epoch AdamW)

Eight-run factorial under `artifacts/phase1_1/` ([PHASES.md](PHASES.md#phase-11-factorial-decision)):

- **Fixed:** `--conv-stem --rel-pos --pool attn`
- **Axes:** `--mixer conv|linear`; default 4×256 vs `--dim 384 --n-layers 6`; `--swiglu` vs `--no-ffn`

`--rel-pos` with conv/linear is supported (sequence-level relative bias; attention path unchanged). Details: [ARCHITECTURES.md](ARCHITECTURES.md) **relpos**.

Design: [PHASES.md](PHASES.md#phase-11-factorial-decision). Results: [REPORT_PHASE1.md](REPORT_PHASE1.md#phase-11--combinations). Rank 1.1: `accuracy_from_eval.py --same-harness-only artifacts/phase1_1/*-eval.json`.

```bash
./scripts/smoke_phase1_1_combos.sh          # optional preflight
./scripts/train_phase1_1_combos.sh            # all 8
./scripts/train_phase1_1_combos.sh conv-w-sw  # one combo by id

./scripts/eval_phase1_1_combos.sh
uv run python scripts/accuracy_from_eval.py --same-harness-only artifacts/phase1_1/*-eval.json
```

## Data — train chunks for JEPA

`prepare` writes `train_chunks.jsonl` (Wikipedia **train** split, same structural chunking as `index-note` and chunked BEIR eval; see [CHUNKING.md](CHUNKING.md)). After re-prepare, delete stale `data/*/eval_tokens/` and `data/bm25_beir_*.json` so eval rebuilds chunk caches. Existing `data/` dirs:

```bash
uv run python -m mini_embed backfill-train-chunks --data data
```

## Train — JEPA pretrain (Phase 2 conv-w-sw)

Defaults target **8GB VRAM** (batch 32). Full spec: [JEPA.md](JEPA.md#implemented-code--defaults).

```bash
./scripts/train_phase2_jepa.sh        # pretrain then contrastive fine-tune (full E2)
# pretrain only (E3 checkpoint): PRETRAIN_ONLY=1 ./scripts/train_phase2_jepa.sh
./scripts/train_phase2_jepa_ft.sh   # fine-tune only, if pretrain already done

# E3 pretrain-only harness eval (no jepa-ft): REPORT_PHASE2.md § Why E3 exists
./scripts/eval_phase2_jepa_e3.sh

uv run python -m mini_embed smoke-pretrain --data data \
  --conv-stem --rel-pos --pool attn --mixer conv --swiglu --dim 48 --n-layers 2 --steps 2
```

Smoke needs `train_chunks.jsonl`; use a toy dir or backfill first.

## Phase 2a screening (conv-w-sw on `data/`)

One knob per run (ROADMAP §2a); combine winners via env vars between passes. Full checklist: [REPORT_PHASE2.md](REPORT_PHASE2.md#before-the-big-run).

```bash
./scripts/train_phase2_screen.sh smoke
./scripts/train_phase2_screen.sh base lr-1e-4      # single Base entry
./scripts/train_phase2_screen.sh base              # all Base entries
WIN_LR=1e-4 ./scripts/train_phase2_screen.sh base temp-0.03
./scripts/train_phase2_screen.sh jepa anti-vicreg-accum4
./scripts/train_phase2_screen.sh jepa --phase knobs
./scripts/train_phase2_screen.sh eval
./scripts/train_phase2_screen.sh rank
```

Artifacts: `artifacts/phase2/conv-w-sw/screen/{base,jepa}/<id>/`. Reference **E1** `artifacts/phase1_1/conv-w-sw` (0.469). Env: `FORCE=1`, `SKIP_GPU_CHECK=1`, `VAL_BEIR_BLEND=0.25`, `MERGE_INIT=…/best` for merge entries. Broader JEPA chunks: `uv run python -m mini_embed backfill-train-chunks-broad --data data`.

## Train — linear-w-sw learning-rate check (done)

Same architecture as `linear-w-sw`. Tried `1e-4` and `6e-4` vs the Phase 1.1 `3e-4` baseline. Neither beat baseline or **conv-w-sw**; linear dropped from Phase 2. Results: [REPORT_PHASE1.md](REPORT_PHASE1.md#learning-rate-check-for-linear-w-sw).

```bash
./scripts/train_linear_w_sw_lr_check.sh
./scripts/eval_linear_w_sw_lr_check.sh
```

## Prod scale (~4M pairs @256)

For a **production** embedder while research is paused. Not comparable to E1 **0.469** on the `data/` @128 harness ([ROADMAP.md](ROADMAP.md) §Scale).

```bash
./scripts/prepare_data_scale.sh          # writes data/scale (long; HF + RAM)
./scripts/train_prod_scale_conv_w_sw.sh  # conv-w-sw, batch 64, lr 1e-4, temp 0.05, 2 epochs
# After Ctrl+C: RESUME=1 ./scripts/train_prod_scale_conv_w_sw.sh
# Needs last/ + train_state.pt (written every 50 steps and on interrupt).

uv run python -m mini_embed eval --ckpt artifacts/prod/conv-w-sw-scale/best --data data/scale \
  --device cpu --beir scifact,nfcorpus --out artifacts/prod/conv-w-sw-scale-eval.json
uv run python -m mini_embed export --from artifacts/prod/conv-w-sw-scale/best \
  --to dist/flit-embed-v3 --model-id flit-embed-v3 --model-version 3
# writes dist/flit-embed-v3/README.md (usage + model details)
```

Caps: `SCALE_PAIR_CAPS` in `src/mini_embed/data.py` (wiki 1M, GooAQ 2M, …). MS MARCO uses v1.1 until a v2.1 loader lands.

## Train — Scale legacy ([SCALE.md](SCALE.md))

**After Phase 2 lock** only. Copy flags from the winning `artifacts/phase1_1/<id>/best/config.json` onto `--data data/prod-len256` (see [SCALE.md](SCALE.md) example).

## Eval

```bash
uv run python -m mini_embed eval --ckpt artifacts/rope/best --data data \
  --beir scifact,nfcorpus --out artifacts/rope-eval.json

# After Phase 2 ternary QAT (parent = locked float ckpt):
uv run python -m mini_embed eval --ckpt artifacts/ternary-full/best --data data \
  --device cpu --beir scifact,nfcorpus --out artifacts/ternary-full-eval.json
```

Rank (same harness only):

```bash
uv run python scripts/accuracy_from_eval.py --same-harness-only artifacts/float-eval.json artifacts/convstem-eval.json
uv run python scripts/accuracy_from_eval.py --same-harness-only artifacts/phase1_1/*-eval.json
# Needs a checkpoint trained with --sparse (Phase 1.1 runs have no sparse head):
uv run python scripts/sparse_weight_sweep.py --ckpt artifacts/phase2/<finalist>-sparse/best --data data
```

## Export production bundle

Copy a trained checkpoint into a fixed directory for the backend (no `--ckpt` at serve time):

```bash
uv run python -m mini_embed export \
  --from artifacts/<locked-ternary>/best \
  --to dist/flit-embed-v3 \
  --model-id flit-embed-v3 --model-version 3
```

Export writes a self-contained bundle: weights, tokenizer, inference runtime
(`mini_embed/`, `embed.py`), `requirements.txt`, and `README.md`.
Give that directory to the consuming app.

## Production CLI (notes + queries)

Chunking: `title` + `\n\n` + `body`, then token windows (`max_len` from bundle, overlap 32). Cosine-ready L2-normalized dense vectors.

```bash
export FLIT_EMBED_MODEL_DIR=/path/to/flit-embed-v3

uv run python -m mini_embed index-note --title "My note" --body "Paragraph one."
uv run python -m mini_embed index-note --json note.json
uv run python -m mini_embed embed-query --text "find my note"
```

Stdout is JSON (`chunks[]` with `ordinal`, `text`, `start`, `end`, `embedding`; queries return a single `embedding`). `start`/`end` are 0-based exclusive-end character offsets into `title\n\nbody`.

## Infer (research checkpoints)

```bash
uv run python -m mini_embed encode --ckpt artifacts/float/best --text "hello"
uv run python -m mini_embed index --ckpt artifacts/float/best --chunks data/test_chunks.jsonl --out artifacts/index
uv run python -m mini_embed search --ckpt artifacts/float/best --index artifacts/index --query "hello" --k 10
```

## Tests

```bash
uv run ruff check src tests scripts
uv run pytest
```