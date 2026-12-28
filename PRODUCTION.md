# Production models (Phase 2)

Phase 2 follow-up to the **research comparison** in [REPORT.md](REPORT.md). Phase 1 ran single-change ablations on 100k Wikipedia articles, `max_len` 128, and seed 42. This document defines **three production SKUs** trained on **`data/prod-len256`** with **combined architectures** inferred from that grid.

| Doc | Role |
| --- | --- |
| [REPORT.md](REPORT.md) | Research phase: rankings, value score, baselines |
| [PRODUCTION_REPORT.md](PRODUCTION_REPORT.md) | Production phase: eval rankings and conclusions |
| [PRODUCTION.md](PRODUCTION.md) | What we ship: SKUs, pipeline, gates |
| [RUNBOOK.md](RUNBOOK.md) | Commands (research grid + production pipeline) |
| [README.md](README.md) | Project overview |

## Research traceability

| Production SKU | Research evidence (measured) | Inferred combination | Not chosen from research |
| --- | --- | --- | --- |
| **prod-standard** | conv-stem (acc 0.569, rare 0.724); relpos (0.930 / 0.666 title/rare); ternary-full ≈ float at 5.38M ship | conv-stem + rel-pos | hash (value, weak rare); no-sphere; asymmetric |
| **prod-wide** | wide (SciFact 0.333, NFCorpus 0.167); conv-stem / relpos Wikipedia gains | wide + conv-stem + rel-pos | loops2; queue |
| **prod-hybrid** | sparse hybrid @0.3 (title 0.954, rare 0.748, SciFact 0.360); sparse dense-only ≈ float | conv-stem + rel-pos + sparse encoder | Undocumented index cost (2.28G research index) |

## What changed vs Phase 1 research

| Dimension | Research | Production |
| --- | --- | --- |
| Data | `data/`, 100k articles, max_len **128** | `data/prod-len256`, **200k** articles, max_len **256** |
| Architecture | One flag per run | Combined flags per SKU |
| Training | 1 epoch, Adam | **2 epochs**, AdamW wd=0.01 |
| Checkpoint | Title val R@10 only (research) | **0.4× title + 0.6× rare** val score ([`train.py`](src/mini_embed/train.py)) |
| Ship | Mostly float in grid | **ternary-full** for standard + wide when eval tolerance passes |

**Comparability:** Production BEIR/Wikipedia scores use **256-token** truncation and a different pair mix. Compare prod runs to research **at respective snapshots**; absolute numbers are not directly interchangeable.

## SKU matrix

| SKU | Architecture flags | Train output | Ship checkpoint |
| --- | --- | --- | --- |
| prod-standard | `--conv-stem --rel-pos` | `artifacts/prod-standard` → `artifacts/prod-standard-ternary` | `prod-standard-ternary/best` |
| prod-wide | `--conv-stem --rel-pos --dim 384 --n-layers 6` | `artifacts/prod-wide` → `artifacts/prod-wide-ternary` | `prod-wide-ternary/best` or float if QAT regresses |
| prod-hybrid | `--conv-stem --rel-pos --sparse` | `artifacts/prod-hybrid` | `prod-hybrid/best` + index `--sparse-weight <w>` |

All SKUs: sphere encoder (default), shared query/document weights, `--mixer attn`, rare training pairs on, seed 42.

## Hypotheses (record pass/fail in REPORT Production follow-up)

1. conv-stem + rel-pos beats either alone on prod data.
2. Scaled data + len 256 moves BEIR and rare-later-chunk slices more than another small Wikipedia-only tweak.
3. prod-hybrid closes more of the BM25 gap than any dense-only prod SKU.
4. Ternary on combined encoders stays within ~2 pt of float on title, rare, SciFact, NFCorpus.

## Pipeline

### 1. Prepare (once)

```bash
uv run python -m mini_embed prepare \
  --max-articles 200000 \
  --max-len 256 \
  --out data/prod-len256
```

Record `manifest.json` pair counts. Ternary `--max-steps` for one epoch ≈ `ceil(train_pairs / 64)`.

### 2. Train float (GPU)

```bash
uv run python -m mini_embed train --stage float --data data/prod-len256 \
  --conv-stem --rel-pos --out artifacts/prod-standard --seed 42 --epochs 2 \
  --optimizer adamw --weight-decay 0.01

uv run python -m mini_embed train --stage float --data data/prod-len256 \
  --conv-stem --rel-pos --dim 384 --n-layers 6 \
  --out artifacts/prod-wide --seed 42 --epochs 2 \
  --optimizer adamw --weight-decay 0.01

uv run python -m mini_embed train --stage float --data data/prod-len256 \
  --conv-stem --rel-pos --sparse \
  --out artifacts/prod-hybrid --seed 42 --epochs 2 \
  --optimizer adamw --weight-decay 0.01
```

### 3. Ternary export (standard + wide)

Replace `STEPS` with one-epoch step count from manifest.

```bash
uv run python -m mini_embed train --stage ternary \
  --init artifacts/prod-standard/best --data data/prod-len256 \
  --conv-stem --rel-pos --out artifacts/prod-standard-ternary \
  --max-steps STEPS

uv run python -m mini_embed train --stage ternary \
  --init artifacts/prod-wide/best --data data/prod-len256 \
  --conv-stem --rel-pos --dim 384 --n-layers 6 \
  --out artifacts/prod-wide-ternary --max-steps STEPS
```

### 4. Eval

```bash
uv run python -m mini_embed eval --ckpt artifacts/prod-standard-ternary/best \
  --data data/prod-len256 --device cpu --beir scifact,nfcorpus \
  --out artifacts/prod-standard-eval.json

uv run python -m mini_embed eval --ckpt artifacts/prod-wide-ternary/best \
  --data data/prod-len256 --device cpu --beir scifact,nfcorpus \
  --out artifacts/prod-wide-eval.json

uv run python -m mini_embed eval --ckpt artifacts/prod-hybrid/best \
  --data data/prod-len256 --beir scifact,nfcorpus \
  --out artifacts/prod-hybrid-dense-eval.json
```

**Hybrid weight:** pick on val, then eval test:

```bash
uv run python scripts/prod_sparse_weight_sweep.py
# then:
uv run python -m mini_embed eval --ckpt artifacts/prod-hybrid/best \
  --data data/prod-len256 --beir scifact,nfcorpus --sparse-weight 0.3 \
  --out artifacts/prod-hybrid-eval.json
```

### 5. Inference

```bash
# Standard / wide: dense index
uv run python -m mini_embed index --ckpt artifacts/prod-standard-ternary/best \
  --chunks data/prod-len256/test_chunks.jsonl --out artifacts/prod-standard-index

uv run python -m mini_embed search --ckpt artifacts/prod-standard-ternary/best \
  --index artifacts/prod-standard-index --query "example" --k 10

# Hybrid: sparse index
uv run python -m mini_embed index --ckpt artifacts/prod-hybrid/best \
  --chunks data/prod-len256/test_chunks.jsonl --out artifacts/prod-hybrid-index \
  --sparse-weight 0.3
```

## Acceptance gates (vs Phase 1 research baselines)

| SKU | Research baseline | Production gate |
| --- | --- | --- |
| prod-standard | conv-stem acc 0.569, rare 0.724 | Weighted acc ≥ research conv-stem; ternary within 2 pt of float on four metrics |
| prod-wide | SciFact 0.333, NFCorpus 0.167 | BEIR ≥ research wide |
| prod-hybrid | sparse hybrid 0.954 / 0.748 / 0.360 SciFact | Match or beat on prod data; document index size and search p50 |

Accuracy formula matches REPORT: `(title + 2×rare + SciFact + NFCorpus) / 5`.

## Known limitations (carried from research)

- BM25 still leads on lexical-heavy queries until hybrid or BM25 fusion is used.
- Single seed; brute-force search latency grows with corpus size.
- Sparse hybrid indexes are large (8192-d sparse channel per chunk in v1).