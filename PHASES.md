# Phases

Architecture selection and scale-up use **different data harnesses**. Only compare eval JSON with the same `harness` block (`chunk_policy`, `beir_index`, `test_chunks` sha, `max_len`; see `scripts/accuracy_from_eval.py --same-harness-only`).

**Deploy target:** CPU encode on a small VM. Ship-candidate evals use `eval --device cpu`.

## Phase table

| Phase | Goal | `--data` | Status |
| --- | --- | --- | --- |
| **1** | One architectural flag per run | `data/` (100k, len 128) | Done → [REPORT_PHASE1.md](REPORT_PHASE1.md#overall-ranking-all-single-flag-runs) |
| **1.1** | 2×2×2 factorial on fixed winner stack | `data/` | Done → [REPORT_PHASE1.md](REPORT_PHASE1.md#phase-11--combinations) |
| **2** | Tune **conv-w-sw** (JEPA pretrain comparison, training/inference screen, lock) | `data/`, then ~2M pairs | In progress → [REPORT_PHASE2.md](REPORT_PHASE2.md) · [ROADMAP.md](ROADMAP.md) · [JEPA.md](JEPA.md) |
| **Scale** | Retrain chosen stack only | ~4–5M pairs, len 256 | Exploratory → [SCALE.md](SCALE.md) |

## Accuracy ranking

Implemented in [`src/mini_embed/metrics.py`](src/mini_embed/metrics.py):

```text
cross_topic = (SciFact nDCG@10 + NFCorpus nDCG@10) / 2
accuracy = (2×SciFact + 2×NFCorpus + title R@10 + rare R@10) / 6
```

BEIR counts twice; rare is in-domain Wikipedia (not cross-topic). Encode ms and ship bytes **do not** affect rank.

## Training recipe (1.1, and the starting point for 2)

- Seed 42, batch 64, **2 epochs**, AdamW wd=0.01  
- Val checkpoint: **0.4× title + 0.6× rare** ([`train.py`](src/mini_embed/train.py))  
- Ternary: full-epoch QAT after float `best`

## Docs and commands

| File | Contents |
| --- | --- |
| [README.md](README.md) | Project overview + headline results |
| [ARCHITECTURES.md](ARCHITECTURES.md) | Pipeline and Phase 1 variants |
| [PHASES.md](PHASES.md) | This file |
| [REPORT_PHASE1.md](REPORT_PHASE1.md) | Phase 1 and Phase 1.1 results |
| [REPORT_PHASE2.md](REPORT_PHASE2.md) | Phase 2 results (JEPA E1–E3, partial) |
| [JEPA.md](JEPA.md) | Phase 2 JEPA pretrain spec (E1–E6) |
| [DATASET_V2.md](DATASET_V2.md) | Dataset v2: new contrastive pairs (plan; depends on PR #5) |
| [SCALE.md](SCALE.md) | Scale pipeline + prod-len256 eval |
| [RUNBOOK.md](RUNBOOK.md) | All commands |
| [ROADMAP.md](ROADMAP.md) | Plan from Phase 1.1 to the shipped model |

## Phase 1.1 factorial (decision)

**Fixed** on every run (vs `float` default): `--conv-stem --rel-pos --pool attn`.

**Varied** (8 cells): mixer `--mixer conv|linear` (not attention); scale default 4×256 vs `--dim 384 --n-layers 6`; FFN `--swiglu` vs `--no-ffn`.

Artifacts: `artifacts/phase1_1/<id>/`; scripts `./scripts/train_phase1_1_combos.sh`, `./scripts/eval_phase1_1_combos.sh`. `--rel-pos` with conv/linear uses sequence-level relative bias ([ARCHITECTURES.md](ARCHITECTURES.md#relpos)).

After rank: Phase **2** is **conv-w-sw** only. The [linear-w-sw LR check](REPORT_PHASE1.md#learning-rate-check-for-linear-w-sw) did not beat the `3e-4` baseline or **conv-w-sw**; linear is dropped.

## Phase 2 (tune conv-w-sw)

Finalist: **conv-w-sw** @ 0.469. Runs under `artifacts/phase2/conv-w-sw/`. LR-check artifacts: `artifacts/phase2/linear-w-sw-lr/`. Full sequence: [ROADMAP.md](ROADMAP.md#phase-2--tune-conv-w-sw).

**JEPA pretrain comparison** is part of this phase on **conv-w-sw**. Spec + CLI: [JEPA.md](JEPA.md). `pretrain` writes a checkpoint that `train --init` loads; needs `train_chunks.jsonl` from `prepare` or `backfill-train-chunks`. Stage 2 is the current InfoNCE recipe (`queue_size` defaults to 0). Rank E1–E6 on the same `data/` @128 harness as Phase 1.1 (`eval --device cpu`, composite accuracy, BM25 on the scoreboard). **E2** (pretrain → FT) trails E1 (**0.459** vs **0.469**). **E3** (pretrain-only) is **0.006** on the same harness — not search-ready. See [REPORT_PHASE2.md](REPORT_PHASE2.md#results-e3-jepa-pretrain-only).

Screening stays on `data/`. Confirmation on ~2M pairs, ternary, and inference tuning follow the roadmap.

**Dataset v2** (plan, 2 January 2027): replace Wikipedia-made **train** pairs with generated + human search pairs. JEPA chunks stay as they are. Spec: [DATASET_V2.md](DATASET_V2.md). Depends on sentence-window chunking in [PR #5](https://github.com/Flit-PKM/mini_embed/pull/5).