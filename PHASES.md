# Phases

Architecture selection and scale-up use **different data harnesses**. Only compare eval JSON with the same `harness` block (or use `scripts/accuracy_from_eval.py --same-harness-only`).

**Deploy target:** CPU encode on a small VM. Ship-candidate evals use `eval --device cpu`.

## Phase table

| Phase | Goal | `--data` | Status |
| --- | --- | --- | --- |
| **1** | One architectural flag per run | `data/` (100k, len 128) | Done → [REPORT.md](REPORT.md#overall-ranking-all-single-flag-runs) |
| **1.1** | 2×2×2 factorial on fixed winner stack | `data/` | In progress → [§ Phase 1.1](#phase-11-factorial-decision) below |
| **2** | Tune training and inference for the top 3–4 finalists (including a JEPA pretrain comparison), then lock one | `data/`, then ~2M pairs | After 1.1 eval + rank → [§ Phase 2](#phase-2-tune-each-finalist) · [ROADMAP.md](ROADMAP.md) · [JEPA.md](JEPA.md) |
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
| [REPORT.md](REPORT.md) | Phase 1 single-flag results only |
| [JEPA.md](JEPA.md) | Phase 2 JEPA pretrain spec (E1–E6) |
| [SCALE.md](SCALE.md) | Scale pipeline + prod-len256 eval |
| [RUNBOOK.md](RUNBOOK.md) | All commands |
| [ROADMAP.md](ROADMAP.md) | Plan from Phase 1.1 to the shipped model |

## Phase 1.1 factorial (decision)

**Fixed** on every run (vs `float` default): `--conv-stem --rel-pos --pool attn`.

**Varied** (8 cells): mixer `--mixer conv|linear` (not attention); scale default 4×256 vs `--dim 384 --n-layers 6`; FFN `--swiglu` vs `--no-ffn`.

Artifacts: `artifacts/phase1_1/<id>/`; scripts `./scripts/train_phase1_1_combos.sh`, `./scripts/eval_phase1_1_combos.sh`. `--rel-pos` with conv/linear uses sequence-level relative bias ([ARCHITECTURES.md](ARCHITECTURES.md#relpos)).

After rank: shortlist 3–4 finalists, tune each in Phase **2**, and **Scale** the winner on a larger dataset ([ROADMAP.md](ROADMAP.md)).

## Phase 2 (tune each finalist)

Freeze each finalist's architecture. Same tuning budget per finalist. Runs under `artifacts/phase2/<finalist>/`. Full sequence: [ROADMAP.md](ROADMAP.md#phase-2--tune-each-finalist).

**JEPA pretrain comparison** is part of this phase, run on the Phase 1.1 winner / finalists. Spec: [JEPA.md](JEPA.md). Proposed `pretrain` writes a checkpoint that existing `train --init` loads; stage 2 is the current InfoNCE recipe (`queue_size` defaults to 0). Rank E1–E6 on the same `data/` @128 harness as Phase 1.1 (`eval --device cpu`, composite accuracy, BM25 on the scoreboard). All JEPA hyperparameters in that spec are starting points; there are no JEPA scores yet.

Screening stays on `data/`. Confirmation on ~2M pairs, ternary, and inference tuning follow the roadmap.