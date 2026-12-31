# Scale retrain (`data/prod-len256`)

Retrain the **Phase 2 ship stack** on a larger deploy snapshot. **Not** used to pick architecture — that happens on `data/` ([PHASES.md](PHASES.md), [REPORT_PHASE1.md](REPORT_PHASE1.md)).

Architecture is chosen on **`data/`** @128 ([REPORT_PHASE1.md](REPORT_PHASE1.md) Phase 1; combinations in Phase 1.1 under `artifacts/phase1_1/` per [PHASES.md](PHASES.md)). This file is only for **retraining the Phase 2 lock** on a bigger snapshot — scores here are **not** comparable to Phase 1 without matching `max_len` and corpus.

Existing `artifacts/prod-*` runs are an **exploratory** pre-lock pass (`conv-stem` + `rel-pos` placeholders). Useful for CPU latency and index size; **do not** rank them against [REPORT_PHASE1.md](REPORT_PHASE1.md) Phase 1 rows. After 1.1, retrain scale with the **winner’s CLI flags**, not these placeholders alone.

## Pipeline

Prepare once:

```bash
uv run python -m mini_embed prepare --max-articles 200000 --max-len 256 --out data/prod-len256
```

Train (GPU) — use **Phase 2 winner flags** from `artifacts/phase1_1/<id>/best/config.json` (example placeholder until lock):

```bash
# Example only — copy extra args from the locked 1.1 winner (mixer, pool, swiglu, wide, etc.)
uv run python -m mini_embed train --stage float --data data/prod-len256 \
  --conv-stem --rel-pos --pool attn --mixer conv --swiglu \
  --out artifacts/prod-locked-float --seed 42 --epochs 2 \
  --optimizer adamw --weight-decay 0.01
# hybrid: add --sparse on the same stack → artifacts/prod-locked-hybrid
```

Ternary (`STEPS` = one epoch from manifest):

```bash
uv run python -m mini_embed train --stage ternary \
  --init artifacts/prod-standard/best --data data/prod-len256 \
  --conv-stem --rel-pos --out artifacts/prod-standard-ternary --max-steps STEPS
```

Eval (CPU):

```bash
uv run python -m mini_embed eval --ckpt artifacts/prod-standard-ternary/best \
  --data data/prod-len256 --device cpu --beir scifact,nfcorpus \
  --out artifacts/prod-standard-eval.json
```

Hybrid: dense eval + `--sparse-weight 0.3` on test after `scripts/sparse_weight_sweep.py --data data/prod-len256 --ckpt artifacts/prod-hybrid/best`.

More commands: [RUNBOOK.md](RUNBOOK.md).

## Exploratory results (this harness only)

Historical exploratory run (artifacts removed; retrain after Phase 2 lock). Seed 42, ~980k pairs, 2× float epoch + ternary on standard/wide. Rank by [accuracy](PHASES.md#accuracy-ranking) (same formula as Phase 1); BM25 on **this** dir is the ceiling.

| rank | model | accuracy | cross-topic | rare R@10 | SciFact | encode p50 | ship |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| — | BM25 | 0.626 | 0.448 | 0.976 | 0.605 | — | — |
| 1 | prod-hybrid @0.3 | 0.478 | 0.270 | 0.815 | 0.377 | 2.05 ms | 21.4M |
| 2 | prod-wide-ternary | 0.470 | 0.261 | 0.807 | 0.356 | 3.23 ms | 11.5M |
| 3 | prod-standard-ternary | 0.461 | 0.255 | 0.782 | 0.347 | 1.82 ms | 5.38M |

Hybrid index ~1.89G; search p50 ~130 ms on 55,971 chunks. Sources (historical): removed `artifacts/prod-*-ternary*-eval.json`; see table above, `data/prod-len256/manifest.json`.