# Runbook

Operational commands for `mini_embed`. Purpose, approach, and the summarized result are in [README.md](README.md). The research ranking is in [REPORT.md](REPORT.md). **Production eval report:** [PRODUCTION_REPORT.md](PRODUCTION_REPORT.md). **Production pipeline:** [PRODUCTION.md](PRODUCTION.md).

## Setup

```bash
uv sync --extra dev
```

Training uses a local NVIDIA GPU when CUDA is available. Interactive `encode` / `index` / `search` stay on CPU. Float eval accuracy encode uses CUDA when available. Ternary eval defaults to CPU packed load (ship path). Latency probes are always CPU.

Default logs:

- `prepare` → `data/prepare.log`
- `train` → `artifacts/<run>/train.log`
- `eval` → `<out>.log` (e.g. `artifacts/float-eval.log`)
- `index` → `<index-dir>/index.log`

```bash
uv run python -m mini_embed train --stage float --log-level DEBUG
uv run python -m mini_embed search --ckpt artifacts/ternary/best --index artifacts/index --query "unit sphere embeddings"
```

Python: `mini_embed.log.setup_logging()`

## Prepare

Dry run, then full baseline:

```bash
uv run python -m mini_embed prepare --max-articles 200 --out data/dryrun --skip-supervised
uv run python -m mini_embed prepare --max-articles 100000
```

Optional outputs (leave default `data/` untouched):

```bash
uv run python -m mini_embed prepare --max-articles 100000 --no-rare-pairs --out data/no-rare
uv run python -m mini_embed prepare --max-articles 100000 --vocab-size 16384 --out data/vocab16k
uv run python -m mini_embed prepare --max-articles 100000 --max-len 256 --out data/len256
uv run python -m mini_embed prepare --max-articles 200000 --out data/wiki200k
```

**Defaults:** rare training pairs **on** (`--no-rare-pairs` to drop). Rule matches eval: title token length ≥ 4, appears in ≤ 2 training titles, paired with lead. `--vocab-size` / `--max-len` require training and eval on the same `--data` dir.

**Behavior:** one Wikipedia pass (train-split articles → BPE samples → BPE → pairs/chunks from cache); supervised streams overlap that pass; val/test chunks written; train chunks not materialized. **Ctrl+C** exits 130; partial dirs are incomplete. BPE tie-breaking can change `tokenizer.json` across prepares—re-prepare before training if fingerprints must match.

**Sources & caps:** Wikipedia 200k pairs by **article**; MS MARCO / NQ / GooAQ / NLI / StackExchange / Quora at documented caps (recent baseline: **75,719** MS MARCO train pairs under the 200k cap). Outputs: `pairs_*.jsonl`, `val_chunks.jsonl`, `test_chunks.jsonl`, `wiki_eval_val.jsonl`, `wiki_eval.jsonl`, `tokenizer.json`, `manifest.json`.

BEIR (SciFact, NFCorpus, FiQA) is eval-only—never train on BEIR test queries. Default eval: SciFact + NFCorpus.

## Production pipeline (Phase 2)

Follow-up to the research ablation grid. See [PRODUCTION.md](PRODUCTION.md) for traceability, SKUs, and acceptance gates.

```bash
uv run python -m mini_embed prepare --max-articles 200000 --max-len 256 --out data/prod-len256

uv run python -m mini_embed train --stage float --data data/prod-len256 \
  --conv-stem --rel-pos --out artifacts/prod-standard --seed 42 --epochs 2 \
  --optimizer adamw --weight-decay 0.01

uv run python -m mini_embed train --stage ternary \
  --init artifacts/prod-standard/best --data data/prod-len256 \
  --conv-stem --rel-pos --out artifacts/prod-standard-ternary --max-steps STEPS

uv run python -m mini_embed eval --ckpt artifacts/prod-standard-ternary/best \
  --data data/prod-len256 --device cpu --beir scifact,nfcorpus \
  --out artifacts/prod-standard-eval.json
```

Repeat for `prod-wide`, `prod-hybrid`, and ternary wide per PRODUCTION.md. Hybrid weight sweep: `uv run python scripts/prod_sparse_weight_sweep.py`.

## Train

### Research / ablation grid (seed 42)

```bash
uv run python -m mini_embed train --stage float --seed 42
uv run python -m mini_embed train --stage float --no-sphere --seed 42
uv run python -m mini_embed train --stage ternary --init artifacts/float/best
```

`--no-sphere` → `artifacts/float-nosphere` unless `--out` is set. Ternary QAT defaults to **¼ epoch** unless `--max-steps` is set.

### Experiment grid

One `--out` per run. Same checkpoint rules: title R@10 on shuffled `wiki_eval_val.jsonl`; `--init` requires matching architecture and `max_len`.

| Flags | Output dir |
| --- | --- |
| `--batch-size 256` | `artifacts/float-bs256` |
| `--optimizer adamw --weight-decay 0.01` | `artifacts/float-adamw` |
| `--queue-size 4096` | `artifacts/float-queue` |
| `--data data/no-rare` | `artifacts/float-no-rare` |
| `--stage ternary --init artifacts/float/best --max-steps 13956` | `artifacts/ternary-full` |
| `--mixer hash` | `artifacts/hash` |
| `--mixer conv` | `artifacts/conv` |
| `--mixer linear` | `artifacts/linear` |
| `--rel-pos` (requires attn mixer) | `artifacts/relpos` |
| `--conv-stem` | `artifacts/convstem` |
| `--n-loops 2` | `artifacts/loops2` |
| `--asymmetric` | `artifacts/asymmetric` |
| `--sparse` | `artifacts/sparse` |
| `--matryoshka` | `artifacts/matryoshka` |
| `--dim 384 --n-layers 6` | `artifacts/wide` |
| `--extra-pairs data/notes_pairs.jsonl --init artifacts/float/best` | `artifacts/notes` |

```bash
uv run python -m mini_embed train --stage float --batch-size 256 --out artifacts/float-bs256
uv run python -m mini_embed train --stage float --optimizer adamw --weight-decay 0.01 --out artifacts/float-adamw
uv run python -m mini_embed train --stage float --queue-size 4096 --out artifacts/float-queue
uv run python -m mini_embed train --stage float --data data/no-rare --out artifacts/float-no-rare
uv run python -m mini_embed train --stage ternary --init artifacts/float/best --max-steps 13956 --out artifacts/ternary-full
uv run python -m mini_embed train --stage float --mixer hash --out artifacts/hash
uv run python -m mini_embed train --stage float --mixer conv --out artifacts/conv
uv run python -m mini_embed train --stage float --mixer linear --out artifacts/linear
uv run python -m mini_embed train --stage float --rel-pos --out artifacts/relpos
uv run python -m mini_embed train --stage float --conv-stem --out artifacts/convstem
uv run python -m mini_embed train --stage float --n-loops 2 --out artifacts/loops2
uv run python -m mini_embed train --stage float --asymmetric --out artifacts/asymmetric
uv run python -m mini_embed train --stage float --sparse --out artifacts/sparse
uv run python -m mini_embed train --stage float --matryoshka --out artifacts/matryoshka
uv run python -m mini_embed train --stage float --dim 384 --n-layers 6 --out artifacts/wide
uv run python -m mini_embed train --stage float --extra-pairs data/notes_pairs.jsonl --init artifacts/float/best --out artifacts/notes
```

Each run writes `run.json`, `metrics.jsonl`, `train_stats.json`, `best` / `last` checkpoints.

## Eval

Reports include Wikipedia slices, BM25 (cached in `data/bm25_wiki.json` when keys match), BEIR, BEIR BM25 on the same tokenizer-truncated text (cached in `data/bm25_beir_<dataset>.json`), `encode_device`, latency, `ship_bytes`. Token ids cache: `data/eval_tokens/<tokenizer-fingerprint>/`. Indexes: e.g. `artifacts/float-eval.index/`, `artifacts/float-eval.scifact.index/`.

### Main comparison

```bash
uv run python -m mini_embed eval --untrained --data data --beir scifact,nfcorpus --out artifacts/untrained-eval.json
uv run python -m mini_embed eval --ckpt artifacts/float/best --data data --beir scifact,nfcorpus --out artifacts/float-eval.json
uv run python -m mini_embed eval --ckpt artifacts/float-nosphere/best --data data --beir scifact,nfcorpus --out artifacts/nosphere-eval.json
uv run python -m mini_embed eval --ckpt artifacts/ternary/best --data data --device cpu --beir scifact,nfcorpus --out artifacts/ternary-eval.json
```

### Index / hybrid variants

```bash
uv run python -m mini_embed eval --ckpt artifacts/float/best --data data --beir scifact,nfcorpus --index-dtype int8 --out artifacts/float-int8-eval.json
uv run python -m mini_embed eval --ckpt artifacts/float/best --data data --beir scifact,nfcorpus --index-dtype binary --binary-rescore --out artifacts/float-binary-eval.json
uv run python -m mini_embed eval --ckpt artifacts/matryoshka/best --data data --beir scifact,nfcorpus --dims 64,128,256 --out artifacts/matryoshka-eval.json
uv run python -m mini_embed eval --ckpt artifacts/sparse/best --data data --beir scifact,nfcorpus --sparse-weight 0.3 --out artifacts/sparse-eval.json
```

(`article_pool` is already in default Wikipedia reports; `--article-pool` only changes index build metadata.)

### Experiment checkpoints (full reports)

```bash
uv run python -m mini_embed eval --ckpt artifacts/float-bs256/best --data data --beir scifact,nfcorpus --out artifacts/float-bs256-eval.json
uv run python -m mini_embed eval --ckpt artifacts/float-adamw/best --data data --beir scifact,nfcorpus --out artifacts/float-adamw-eval.json
uv run python -m mini_embed eval --ckpt artifacts/float-queue/best --data data --beir scifact,nfcorpus --out artifacts/float-queue-eval.json
uv run python -m mini_embed eval --ckpt artifacts/float-no-rare/best --data data/no-rare --beir scifact,nfcorpus --out artifacts/float-no-rare-eval.json
uv run python -m mini_embed eval --ckpt artifacts/ternary-full/best --data data --device cpu --beir scifact,nfcorpus --out artifacts/ternary-full-eval.json
uv run python -m mini_embed eval --ckpt artifacts/hash/best --data data --beir scifact,nfcorpus --out artifacts/hash-eval.json
uv run python -m mini_embed eval --ckpt artifacts/conv/best --data data --beir scifact,nfcorpus --out artifacts/conv-eval.json
uv run python -m mini_embed eval --ckpt artifacts/linear/best --data data --beir scifact,nfcorpus --out artifacts/linear-eval.json
uv run python -m mini_embed eval --ckpt artifacts/relpos/best --data data --beir scifact,nfcorpus --out artifacts/relpos-eval.json
uv run python -m mini_embed eval --ckpt artifacts/convstem/best --data data --beir scifact,nfcorpus --out artifacts/convstem-eval.json
uv run python -m mini_embed eval --ckpt artifacts/loops2/best --data data --beir scifact,nfcorpus --out artifacts/loops2-eval.json
uv run python -m mini_embed eval --ckpt artifacts/asymmetric/best --data data --beir scifact,nfcorpus --out artifacts/asymmetric-eval.json
uv run python -m mini_embed eval --ckpt artifacts/wide/best --data data --beir scifact,nfcorpus --out artifacts/wide-eval.json
```

Matryoshka and sparse hybrid evals are in **Index / hybrid variants** above (`--dims`, `--sparse-weight`).

After notes training:

```bash
uv run python -m mini_embed eval --ckpt artifacts/notes/best --data data --beir scifact,nfcorpus --out artifacts/notes-eval.json
```

`--device` overrides accuracy encode device (ternary defaults to CPU). Latency is always CPU.

## Infer

```bash
uv run python -m mini_embed encode --ckpt artifacts/ternary/best --text "sphere training"
uv run python -m mini_embed index --ckpt artifacts/ternary/best --chunks data/test_chunks.jsonl --out artifacts/index
uv run python -m mini_embed search --ckpt artifacts/ternary/best --index artifacts/index --query "unit sphere embeddings" --k 10
uv run python -m mini_embed index --ckpt artifacts/float/best --chunks data/test_chunks.jsonl --out artifacts/index-int8 --index-dtype int8
```

```python
from mini_embed import Embedder, Index

embedder = Embedder.load("artifacts/ternary/best")
vectors = embedder.encode(["a note chunk"])
index = Index.build(embedder, [{"id": "1", "text": "a note chunk"}])
hits = index.search_text(embedder, "note", k=5)
```

Reindex when `model_id` or tokenizer fingerprint changes. `search` checks `tokenizer_hash`.

## Tests

```bash
uv run ruff check src tests
uv run pytest
```