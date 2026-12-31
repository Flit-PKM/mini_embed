# JEPA pretraining — Phase 2 design

*Lab notebook for a self-supervised stage before contrastive fine-tuning.*

Phase map: [PHASES.md](PHASES.md). Plan: [ROADMAP.md](ROADMAP.md). Pipeline glossary: [ARCHITECTURES.md](ARCHITECTURES.md). Commands: [RUNBOOK.md](RUNBOOK.md).

---

## Implemented (code + defaults)

| Piece | Location / choice |
| --- | --- |
| **Train chunks** | `prepare` writes `train_chunks.jsonl`; existing dirs: `backfill-train-chunks` |
| **Pretrain** | [`src/mini_embed/pretrain.py`](src/mini_embed/pretrain.py), CLI `python -m mini_embed pretrain` |
| **JEPA distance** | `1 − cosine` on L2-normalized span targets (matches search geometry) |
| **Anti-collapse** | **VICReg** on `z_pred` — batch **32** &lt; dim **384** on conv-w-sw; log-det skipped |
| **Batch size** | **32** default (8GB VRAM: context + EMA target + predictor; contrastive `train` stays 64) |
| **Masking** | Learned `mask_token` after `tok`; contiguous span, **25%** of non-pad length |
| **Target** | EMA `SphereEncoder`, mean-pool token states over masked span, L2 norm |
| **Context** | Masked embeddings → full tower → existing **attn pool** → 2-layer MLP predictor (+ span position) |
| **EMA** | Start **0.996**, cosine schedule → **1.0** over the run |
| **Checkpoint** | `best/` = context encoder only (`train --init`); `jepa_aux.pt` = EMA + predictor + mask (resume only) |
| **Val during pretrain** | Same **0.4× title + 0.6× rare** Wikipedia val recall as `train` |
| **Scripts** | [`scripts/train_phase2_jepa.sh`](scripts/train_phase2_jepa.sh), [`scripts/train_phase2_jepa_ft.sh`](scripts/train_phase2_jepa_ft.sh) |

Same-harness JEPA scores: **E2** done ([REPORT_PHASE2.md](REPORT_PHASE2.md#results-e2-pretrain--pair-training-vs-e1-pair-training-only)); **E3** pretrain-only eval not run yet ([why E3](REPORT_PHASE2.md#why-e3-exists)).

---

## Goal

I want the encoder to learn broad meaning from **plain unlabeled text** before the existing contrastive recipe fine-tunes it for search. The bet is a JEPA-style stage: hide part of a chunk, predict the hidden part’s embedding from the rest, then hand the weights to `train`.

Everything still gets judged on the existing same-harness eval: SciFact / NFCorpus nDCG@10, Wikipedia title and rare R@10, composite [accuracy](PHASES.md#accuracy-ranking), BM25 on the scoreboard. Same `data/` harness, seed 42, `eval --device cpu`. **Same harness or no rank.**

Where I am starting from: Phase 1 best neural accuracy **0.455** (`wide`) vs BM25 **0.590** ([REPORT_PHASE1.md](REPORT_PHASE1.md#overall-ranking-all-single-flag-runs)). Phase **1.1** is done: **conv-w-sw** leads at **0.469** ([REPORT_PHASE1.md](REPORT_PHASE1.md#phase-11--combinations)). The linear-w-sw LR check did not advance linear ([REPORT_PHASE1.md](REPORT_PHASE1.md#learning-rate-check-for-linear-w-sw)). Phase **2** tunes **conv-w-sw** only. This JEPA comparison is part of that plan.

---

## How it plugs into the existing code

I reuse what already ships; see **Implemented** above for what landed in the repo.

### Context encoder

`SphereEncoder` in [`src/mini_embed/model.py`](src/mini_embed/model.py) stays the context encoder, **unchanged**: mixers (`attn` / `conv` / `linear`), optional conv stem, `SphereBlock` updates, pooling (`mean` or `attn` on the 1.1 stack), L2-normalized output via `l2norm`. Architecture flags come from the Phase 1.1 finalist’s `config.json` (`--conv-stem --rel-pos --pool attn`, plus that cell’s mixer / width / FFN). `DualEncoder` (`--asymmetric`) stays out of this comparison; Phase 1 scored it 0.404, and the 1.1 stack uses a shared tower.

`SphereEncoder.forward` today always pools to one vector. JEPA needs token states as well, so a proposed path would call the existing `token_states` then pool (full chunk, or a span). Serving still uses the pooled fingerprint.

### Target encoder

Proposed: an EMA copy of the same `SphereEncoder`. Stop-gradient on the target. Momentum starts near **0.996** and follows a cosine schedule toward **1.0** — starting point, not a measured setting. After each optimizer step:

```text
θ_target ← m · θ_target + (1 − m) · θ_context
```

The target receives gradients only through the EMA update. I keep the EMA weights in the pretrain checkpoint for resume; stage 2 loads the **context** encoder.

### Stage 2 — existing contrastive `train`

Today `train` (`src/mini_embed/train.py`, CLI `python -m mini_embed train`) runs InfoNCE (`info_nce`) on query/positive pairs from `pairs_train.jsonl`. `--init` already loads a checkpoint through `load_model` and `_assert_init_compatible` (architecture keys and `max_len` must match). Ternary QAT already uses that path (`--stage ternary --init …`).

Proposed hand-off: `pretrain` writes a checkpoint in the same layout `save_checkpoint` uses (`weights.pt`, `config.json`, `tokenizer.json`) so

```bash
# Copy architecture flags from the finalist checkpoint; train rejects a mismatch.
uv run python -m mini_embed train --stage float --init artifacts/phase2/<finalist>/jepa/best \
  --data data --seed 42 --epochs 2 --optimizer adamw --weight-decay 0.01 \
  --conv-stem --rel-pos --pool attn \
  --out artifacts/phase2/<finalist>/jepa-ft
```

Starting point for stage 2: shorter schedule and/or lower LR than the Phase 1 recipe (`3e-4`, batch 64, 2 epochs). Exact values wait on a run.

`queue_size` on `train` **defaults to 0**. The Phase 1 `float-queue` row scored **0.308** and was dropped ([REPORT_PHASE1.md](REPORT_PHASE1.md), [ROADMAP.md](ROADMAP.md)). Stage 2 is **InfoNCE**; the negative queue stays optional (`--queue-size`).

Also allow a **pretrain-only** eval: skip stage 2, run the existing `eval` on the JEPA context encoder, and see whether cosine search still needs the contrastive pass.

### Same-harness eval

Reuse `python -m mini_embed eval --ckpt … --data data --beir scifact,nfcorpus --device cpu` and `scripts/accuracy_from_eval.py`. Rank with the same harness block (`data_dir`, `max_len`, test-chunk hashes). When comparing a Phase 2 `data/phase2/` confirm run with Phase 1, leave `--same-harness-only` off — [ROADMAP.md](ROADMAP.md) already notes that a different data folder is a different setup. JEPA screening stays on `data/` @128 so it can sit next to the Phase 1.1 rows.

Val checkpointing during today’s `train` is **0.4× title + 0.6× rare**. Pretrain has no pair labels; proposed checkpointing watches collapse monitors plus a cheap Wikipedia val recall on the context encoder, then the real decision is the same composite after `eval`.

### Tokenizer and chunking already in the repo

`ByteBPE` ([`src/mini_embed/tokenizer.py`](src/mini_embed/tokenizer.py)): `PAD=0`, bytes `1..256`, merges from `257`. The vocab has **no mask token**. Vocab stays unchanged. Proposed masking: a **learned mask vector** written over the span at the embedding stage (`SphereEncoder.tok` output), before positions / stem / blocks.

Serving and eval already share one chunk policy: `chunk_token_ids` / `chunk_note_texts` — title + body, token windows of `max_len` (128 on `data/`), overlap **32** ([`src/mini_embed/chunking.py`](src/mini_embed/chunking.py), [`src/mini_embed/data.py`](src/mini_embed/data.py)). Pretrain chunks should follow that same policy so the encoder sees the windows search will actually index. `_sentences` in `data.py` already splits on `.!?` and newlines; sentence masking can reuse that splitter.

---

## Pieces (reference)

| Piece | Role |
| --- | --- |
| Masked-span text dataset | `train_chunks.jsonl`; `ChunkTextDataset` + span sampling in `collate_jepa`. |
| Learned mask vector | `JEPAModule.mask_token`; not saved in serving checkpoint. |
| Predictor | `JEPAPredictor`: MLP on pooled context + normalized span endpoints. |
| EMA target | `target_encoder` deep copy; `ema_update` each step. |
| JEPA loss + anti-collapse | `jepa_cosine_loss` + `vicreg_loss` (weights CLI: `--vicreg-weight`, `--vicreg-var`, `--vicreg-cov`). |
| Collapse monitors | `mean_cosine`, `eff_rank`, `dim_std_mean` every 50 steps in `metrics.jsonl`. |
| `pretrain` command | `python -m mini_embed pretrain …` → `train --init …/best`. |

Optional, later: a light reconstruction head (weak decoder or bag-of-words) at small weight. Strong reconstruction pulls vectors toward surface detail; keep the weight small or leave it off.

Artifacts live under `artifacts/phase2/<finalist>/`, same folder rule as the rest of Phase 2.

---

## Loss formulas

Let `z_pred` be the predictor output and `z_tgt` the stop-grad target embedding (L2-normalized if I match search geometry). Batch size `B`, embedding dim `d` (`cfg.dim`: 256 default, 384 on wide).

**JEPA distance** (pick one as the default, ablate the other):

```text
L_jepa = mean_i  smooth_l1(z_pred_i, z_tgt_i)
L_jepa = mean_i  (1 − cosine(z_pred_i, z_tgt_i))
```

**Primary anti-collapse — log-det of batch covariance** (MCR2-style). On (optionally projected) embeddings `Z ∈ R^{B×d}`:

```text
C = cov(Z)                         # d × d
L_collapse = − log det(C + ε I)
L = L_jepa + λ · L_collapse
```

Maximising `log det(C + ε I)` keeps the batch spread out. `ε` is a small ridge so the log stays defined.

**Repo fit:** the Phase 1 / 1.1 recipe uses **batch 64**, and `d` is **256** or **384**. A 64×d batch covariance is singular, so this term as written needs a change at the current batch. Fixes to try, in order of how much they disturb the rest of the recipe:

1. Raise pretrain batch size above `d` (and check GPU memory).
2. Accumulate covariance over several steps before the log-det.
3. Apply log-det on a **lower-dim projection** of the embeddings (`d_proj < B`).
4. Use VICReg (below), which is defined for `B < d`.

**Alternatives to ablate (E4):**

- **VICReg:** variance hinge so each dimension keeps std above a floor, plus covariance penalty on off-diagonal entries.
- **Barlow Twins:** cross-correlation of two views toward the identity.
- **LeJEPA SIGReg:** sketched isotropic Gaussian regularization ([LeJEPA](https://arxiv.org/abs/2511.08544)).

`λ` and the VICReg / SIGReg weights are starting points. I will not quote a score until a same-harness eval exists.

---

## Collapse monitoring

Log during pretrain, every run:

- Covariance eigenvalue spectrum and **effective rank** of the batch (or accumulated) embeddings.
- Mean pairwise cosine of the batch (collapse → cosine near 1).
- Per-dimension std of the embeddings.

If effective rank falls or mean cosine climbs toward 1, stop and change the anti-collapse setup before spending a full contrastive fine-tune.

---

## Experiment plan (E1–E6)

Same harness (`data/` @128), seed 42, compare to the Phase 1.1 winner stack. Give every finalist I include the same JEPA budget. Rank with the existing composite; BM25 stays on the scoreboard.

| Id | What I run | Notes |
| --- | --- | --- |
| **E1** | Winner stack, contrastive only | Baseline. The existing Phase 1.1 checkpoint / recipe. |
| **E2** | JEPA pretrain → contrastive fine-tune | `pretrain`, then `train --init` on the Phase 1 recipe (shorter / lower LR as a starting point). |
| **E3** | JEPA pretrain only | Skip stage 2. Tests whether cosine search still needs the contrastive pass. |
| **E4** | Anti-collapse ablation | log-det vs VICReg vs SIGReg. Barlow Twins if the first three leave the question open. |
| **E5** | Masking ablation | Span vs sentence; mask ratio. |
| **E6** | Byte-level input (later, optional) | Raw UTF-8 bytes + strided conv stem downsampling, as a tokenizer variant. Bytes buy robustness (typos / rare words); they are a separate axis from JEPA meaning. |

E1–E3 answer the Phase 2 question: does JEPA raise the ceiling of the 1.1 winner / finalists on this harness? E4–E5 only run if E2 or E3 is worth keeping. E6 waits until the tokenizer-level question is actually in play.

Screen on `data/` first. If a JEPA recipe wins, carry it into the ~2M-pair confirm with the rest of Phase 2. Unlabeled pretrain text is extra **training** data; the **test** set stays the Phase 1 harness.

### After E3: topic checks, then how the two stages share the run

Plain write-up and the pre-2b checklist: [REPORT_PHASE2.md](REPORT_PHASE2.md#jepa-model-pretrain-then-pair-training-e2e3-and-successors).

**Same text is not harmful.** Pretraining on the same Wikipedia chunks that later appear in pairs adds less, because it shows no new information. Broader unlabeled text is where JEPA should pull ahead. Never pretrain on SciFact or NFCorpus documents.

**Topic-direction checks** (E3, then each schedule below), logged across training:

1. Embed a few hundred Wikipedia chunks with known topics (titles or categories). Same-topic chunks should sit closer than different-topic ones. Clustering score or 2D plot.
2. Share of variance in the top directions, effective rank, and mean pairwise cosine.

Contrastive training also pushes non-matching items apart (**uniformity**; Wang & Isola 2020, https://arxiv.org/abs/2005.10242). These logs show whether JEPA and pair training agree on the shape. If E3 has clear topic structure but weaker search scores, JEPA learned the right thing and the hand-off is where it is lost.

**Three schedules**, same harness and `data/`, after E3 and the gentler hand-off screen. Goal: topic directions from the start (same subject along a shared direction, different subjects apart), instead of reshaping the space only at the end.

| Id | Schedule | Notes |
| --- | --- | --- |
| **(a)** | E2 as is: all JEPA, then all contrastive | Sequential baseline. Full-strength pair training can reshape everything. |
| **(b)** | Split data into slices; per slice, JEPA then contrastive refine | Neither stage drifts far before the other pulls it back. **Block size** is a knob. Large blocks risk tug-of-war; smaller blocks are smoother. |
| **(c)** | Combined loss every step: `JEPA + w × contrastive` | `w` starts low and rises. Smooth “meaning first.” LLM-JEPA combines losses this way (https://arxiv.org/abs/2509.14252). |

Reversing the order of contrastive batches likely does little when data is shuffled. Order matters if batches differ on purpose (easy-to-hard curriculum). That is a later option, not part of this screen.

**Pair-training batch and weight averaging** (both the baseline and this model’s pair-training stage), before 2b:

- **GradCache** (https://arxiv.org/abs/2101.06983): contrastive batch size sets how many wrong answers each step sees. GradCache runs a large batch (for example 512) as small chunks that fit in 8 GB, with the loss still over the whole batch. Screen batch 64 vs a large GradCache batch on `data/`.
- **Checkpoint averaging / model soups** (https://arxiv.org/abs/2203.05482): average the last few checkpoints or different-seed runs. Free at search time; often helps unfamiliar data; less tied to the Wikipedia save rule.
- **Merge across data groups:** fine-tune copies from one shared base, then average. Every copy must start from that same checkpoint. For this model, the JEPA checkpoint is the natural base. If sources pull weights apart, plain averaging blurs; task arithmetic (https://arxiv.org/abs/2212.04089) and TIES-merging (https://arxiv.org/abs/2306.01708) handle that. Screen mixed training vs 2–3 group fine-tunes from the same base, then decide mixing vs merging for 2b.

**Later (after 2b), optional:** a small hashed bigram/trigram memory table (Engram-style, https://arxiv.org/abs/2601.07372) gated into an early layer, so surface names and rare terms have their own store and the JEPA core can stay on meaning. Same harness; watch rare-word recall and cross-topic scores. Applies to the baseline too. Details: [REPORT_PHASE2.md](REPORT_PHASE2.md#later-after-the-big-run-1).

---

## Chunking notes

**Today (keep as the default for rank):** Wikipedia eval chunks and `index-note` both use title + body, `ByteBPE` windows of `max_len`, overlap 32. Note search currently returns per-chunk embeddings; the app decides how to score a note.

**Pretrain:** same windows, so masked-span training sees the same units the index stores.

**Search-side ideas from the brief, still unbuilt:** sentence chunks, or 2–3 sentence overlapping windows, optionally prefixed with note title / heading; note score = max or top-k mean of chunk scores. Any of those would be a **new harness** unless train, eval, and `index-note` all switch together. Serving matches training is a constraint I keep repeating ([README.md](README.md)). Rank sentence-chunk evals only against other sentence-chunk rows.

---

## Risks and open questions

- **Collapse.** JEPA can map everything to one point. Log-det, VICReg, SIGReg, and the monitors above are the defense; none of them have been run here.
- **Batch 64 vs dim 256/384.** Log-det on the raw batch covariance is singular at the current recipe. See the four fixes in the loss section.
- **Unproven for this task.** JEPA for text retrieval still has to beat contrastive-only on this harness. E1 vs E2 vs E3 is the test.
- **Unlabeled corpus.** Which text, and how much. Starting point: Wikipedia train-split articles already sampled for `data/`, same tokenizer, same `article_split` so val/test articles stay out of pretrain. Pair-only sources (GooAQ, MS MARCO, …) are not in `train_chunks.jsonl` yet—see [REPORT_PHASE2.md](REPORT_PHASE2.md#jepa-model-pretrain-then-pair-training-e2e3-and-successors).
- **Compute.** Pretrain is an extra pass over unlabeled chunks, then stage 2. Budget it like the rest of Phase 2: same spend per finalist.
- **Sphere updates.** `SphereBlock` L2-normalizes token states every mix. The predictor and the log-det term have to live with that geometry; I may need to apply anti-collapse on a pre-norm or projected view.
- **Ternary QAT.** Phase 2 still compresses the float parent. A JEPA-initialized float checkpoint has to remain a valid `--init` for `--stage ternary`.
- **Masking with no mask token.** Learned mask vector at embed time; confirm pad positions stay pad (`PAD_ID = 0`) and the mask vector stays off padding.
- **`--init` contract.** Pretrain must emit the same `SphereEncoder` keys `load_model` expects. Predictor and EMA target stay out of the stage-2 graph. Pass the finalist’s architecture flags on `train --init`; `_assert_init_compatible` rejects a mismatch.

---

## Starting-point knobs (untuned)

| Knob | Starting point |
| --- | --- |
| EMA momentum | 0.996 → 1.0, cosine over pretrain |
| Predictor | 1–2 layer MLP |
| JEPA distance | smooth L1 or `1 − cosine` |
| Anti-collapse | log-det, with a batch / projection fix for `B < d` |
| Masking | contiguous spans; sentence spans in E5 |
| Stage 2 | existing InfoNCE `train --init`; queue off (`queue_size` 0) |
| Seed | 42 |

---

## References

- I-JEPA — https://arxiv.org/abs/2301.08243
- LLM-JEPA — https://arxiv.org/abs/2509.14252
- data2vec — https://arxiv.org/abs/2202.03555
- TSDAE — https://arxiv.org/abs/2104.06979
- MCR² — https://arxiv.org/abs/2006.08558
- VICReg — https://arxiv.org/abs/2105.04906
- Barlow Twins — https://arxiv.org/abs/2103.03230
- LeJEPA — https://arxiv.org/abs/2511.08544
- Sentence-BERT — https://arxiv.org/abs/1908.10084
- ByT5 — https://arxiv.org/abs/2105.13626
- CANINE — https://arxiv.org/abs/2103.06874
- Wang & Isola, alignment and uniformity — https://arxiv.org/abs/2005.10242
- GradCache — https://arxiv.org/abs/2101.06983
- Model soups — https://arxiv.org/abs/2203.05482
- Task arithmetic — https://arxiv.org/abs/2212.04089
- TIES-merging — https://arxiv.org/abs/2306.01708
- Engram (hashed n-gram memory) — https://arxiv.org/abs/2601.07372
- fastText — https://arxiv.org/abs/1607.04606
