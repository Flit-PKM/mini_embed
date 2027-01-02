# Roadmap

The plan from the finished Phase 1 research to a shipped embedding model.

**End product:** one model bundle that turns a note or a search query into vectors on a cheap CPU VM. It should retrieve well on Wikipedia and on the SciFact and NFCorpus benchmarks, stay small to download, and be fast enough at query time. BM25 remains the keyword baseline to measure against.

```text
Phase 1      test one building block at a time          (done)
Phase 1.1    combine the good blocks into 8 models      (done)
Shortlist    keep the best 3–4 of those models
Phase 2      tune each finalist cheaply (incl. JEPA pretrain), then confirm on ~2M pairs
Lock         pick the finalist with the highest ceiling
Scale        retrain that one on ~4–5M pairs and longer text
Ship         export the bundle and check it end to end
```

Phases 1 through 2 all use the same test set: the `data/` Wikipedia test queries, SciFact, NFCorpus, 128-token chunks, and the [accuracy score](PHASES.md#accuracy-ranking). Phase 2 adds training data but keeps that test set. Scale uses a different setup, so its scores are compared only with other scale runs.

| Stage | Training pairs | Chunk length |
| --- | ---: | ---: |
| Phase 1, 1.1, and Phase 2 screening | ~0.9M | 128 |
| Phase 2 confirmation | ~2M | 128 |
| Scale | ~4–5M | 256 |

---

## Phase 1 — single building blocks (done)

Each run changed one part of the default `float` model. Results are in [REPORT_PHASE1.md](REPORT_PHASE1.md).

- `float` scores 0.430. The best single changes are **wide** (0.455), **convstem** (0.450), **pool-attn** (0.449), **swiglu** (0.442), and **relpos** (0.441).
- **conv** (0.438) and **linear** (0.434) are the promising alternatives to attention. **no-ffn** (0.431) matches `float` at a smaller size.
- **rope**, **pool-cls**, **pool-first-last**, and **float-queue** failed and are dropped.
- BM25 scores 0.590, above every trained model.

---

## Phase 1.1 — combine the winners (done)

Eight models share one fixed base: `--conv-stem --rel-pos --pool attn`. They vary three choices, two options each:

| Choice | Options |
| --- | --- |
| Token mixer | conv, linear |
| Size | default (4 layers × 256), wide (6 layers × 384) |
| Feed-forward | swiglu, no-ffn |

All eight use the same training recipe as Phase 1. Runs live in `artifacts/phase1_1/`. Details are in [PHASES.md](PHASES.md#phase-11-factorial-decision) and commands in [RUNBOOK.md](RUNBOOK.md). Results: [REPORT_PHASE1.md](REPORT_PHASE1.md#phase-11--combinations).

- **conv-w-sw** 0.469, **linear-w-sw** 0.464, **conv-w-nf** 0.455, then the two default-size SwiGLU runs at 0.451.
- Every combination beat `float` (0.430). Wide and SwiGLU helped in every pairing. Conv beat linear in three of four pairings.
- **BM25** (0.590) is still ahead. `wide` still has the best cross-topic score.

**Done when:** all eight models are trained and evaluated with `./scripts/eval_phase1_1_combos.sh`.

---

## Phase 2 finalist — conv-w-sw

Phase 1.1 results are in [REPORT_PHASE1.md](REPORT_PHASE1.md#phase-11--combinations). **conv-w-sw** leads at 0.469 and encodes in about half the time of **linear-w-sw** (2.80 ms vs 5.15 ms). **conv-w-nf** is 0.014 behind, so it does not get a Phase 2 tuning budget.

The [linear-w-sw learning-rate check](REPORT_PHASE1.md#learning-rate-check-for-linear-w-sw) is **done**: `1e-4` → 0.440, `6e-4` → 0.458, both below the `3e-4` baseline (0.464) and **conv-w-sw** (0.469). **linear-w-sw** is out; Phase 2 tunes **conv-w-sw** only.

---

## Phase 2 — tune conv-w-sw

Freeze **conv-w-sw** architecture. Improve how it is trained and served. Keep runs under `artifacts/phase2/conv-w-sw/` (the LR check artifacts stay in `artifacts/phase2/linear-w-sw-lr/` for the record).

Most of the tuning happens on the cheaper dataset. The JEPA comparison below is part of that screening, on the same harness.

### 2-jepa. JEPA pretrain comparison (same harness)

On **conv-w-sw**, compare contrastive-only training with a JEPA pretrain stage. Spec: [JEPA.md](JEPA.md). **E2** **0.459** vs E1 **0.469**; **E3** (pretrain-only) **0.006** — pair training is required; monolithic JEPA weights are not search-ready ([REPORT_PHASE2.md](REPORT_PHASE2.md)). Do not carry this JEPA recipe into 2b; default 2b path is E1-style unless a revised JEPA beats E1 on screening.

### 2a. Screen training settings on `data/`

Start from the Phase 1 recipe (learning rate `3e-4`, batch 64, 2 epochs, temperature 0.05, AdamW with weight decay 0.01). The Phase 1.1 **conv-w-sw** run is the baseline. Change one setting at a time, about three runs:

1. **Learning rate.** Try `1e-4` and `6e-4`. This is the setting most likely to differ between models, especially for wide ones.
2. **Temperature.** Try `0.03` with the better learning rate. Phase 1 already found `0.07` about the same as `0.05` on `float`.

Leave batch size and weight decay alone unless training is unstable. Skip longer training here, because the larger dataset in the next step already adds more training steps.

### 2-data. Dataset v2 — new contrastive pairs (plan)

Decision 2 January 2027: stop training on Wikipedia-made pairs (title→lead, first sentence→lead, title→every later chunk, chunk first sentence→chunk, rare title word→chunk). Those queries copy the positive, the title→every-chunk rows are noisy, and in-batch masking only hides identical positive text, so chunks of one article act as each other’s negatives. JEPA unlabeled chunks stay as they are. Full steps: [DATASET_V2.md](DATASET_V2.md). This depends on sentence-window chunking in [PR #5](https://github.com/Flit-PKM/mini_embed/pull/5) (open, not merged). Build ~100k passages first, train on the same harness, then decide whether to scale. Do not treat this as done until the code checklist in that notebook lands. E1 and the JEPA model must both be retrained on v2. E1’s counterpart to JEPA is a weak-pair warm-up, then the same clean fine-tune ([DATASET_V2.md](DATASET_V2.md#e1-track-no-jepa-pretraining)).

### 2b. Confirm on ~2M pairs

Build a larger training set once, for example `data/phase2/`:

- Add a `prepare` option to raise the per-source limits in `PAIR_CAPS` (`src/mini_embed/data.py`). Those limits are fixed today, so `--max-articles` alone barely grows the data.
- A rough mix: Wikipedia 400k, GooAQ 600k, StackExchange 300k, NLI 300k, Quora 150k, with Natural Questions and MS MARCO unchanged.
- Reuse the tokenizer and the validation and test files from `data/`, so scores stay comparable with Phase 1. Wikipedia articles are split by a hash of their id, so extra articles do not leak into the existing test set. `accuracy_from_eval.py --same-harness-only` treats a different data folder as a different setup, so leave that flag off when comparing these runs with Phase 1.

Train each remaining finalist once on this set with its screened recipe. Expect roughly twice the time of a Phase 1 run, so about 1.5–3 hours each. If the validation curve is still climbing at the end, try one more epoch on the leader.

Optional training experiments, which need new code and are worth trying only on the leader:

- Hard negatives: train against passages that look similar to the right answer.
- A validation check that also reflects the SciFact and NFCorpus style of retrieval. Today checkpoints are chosen only on Wikipedia title and rare-word queries.

### 2c. Compression

Run **ternary-full** compression on the best float checkpoint of the top two finalists. Compression pushes weights toward −1, 0, and +1 to shrink the download. Compare the compressed model's accuracy and size with its float parent, and keep whichever is the better trade for that finalist.

Pass the same architecture flags as the parent when using `--init`, because training rejects a mismatch.

### 2d. Inference and search

Measure the top two finalists on CPU:

- **Encode speed and model size** from the eval report.
- **Index format:** compare `--index-dtype float32`, `int8`, and `binary` (with `--binary-rescore`) for accuracy, search speed, and index size. This needs no retraining.
- **Hybrid search:** test this on the leader only. Retrain it with `--sparse` added, then choose the mix with `scripts/sparse_weight_sweep.py`. The Phase 1.1 checkpoints have no sparse head, so this needs its own training run. Earlier hybrid indexes were around 2 GB, so weigh that cost.

Optional search work if the measurements call for it:

- Blend BM25 with the dense score without storing the full 8192-dimension sparse vector.
- Store only the top sparse features per chunk.
- Add approximate nearest-neighbor search if brute-force search is too slow for the VM.
- Write a faster ternary CPU kernel only if encoding becomes the bottleneck.

---

## Lock — choose the winner

Pick the finalist with the **highest ceiling**: the best accuracy after its own training and inference tuning, as long as its size and speed fit the VM.

Two-thirds of the accuracy score comes from SciFact and NFCorpus, which have only 300 and 323 test queries. Before locking, check the top two finalists:

- **Extra benchmark.** Evaluate both with `--beir scifact,nfcorpus,fiqa`. FiQA is already supported and adds a third, unrelated domain. Use it as a tiebreaker without changing the main score.
- **Second seed.** If the two are within about 0.01, retrain both with another seed and compare the averages. If they are still tied, prefer the smaller and faster one.
- Write down the locked setup: architecture flags, training recipe, float or ternary, index format, and hybrid weight if used.

**Done when:** one model and its full recipe are recorded.

---

## Scale — train the winner on more data

Retrain only the locked model on a new ~4–5M pair set with 256-token chunks. The existing `data/prod-len256` has only about 1M pairs because of the fixed limits, so replace it. The training commands in [SCALE.md](SCALE.md) still apply.

- A rough mix: Wikipedia 1M, GooAQ 2M, all of StackExchange, NLI, Quora, and Natural Questions, plus about 500k from MS MARCO v2.1. v2.1 needs a small loader change, because the current v1.1 source is already fully used.
- Keep the test set to a fixed size. More Wikipedia articles would otherwise also grow the test set and make evaluation slower.
- Check memory first. Training keeps every pair in RAM and uses about 4.5 GB for 0.9M pairs, so this set could need 30 GB or more of the machine's 62 GB.

1. Train from scratch with the locked architecture and the tuned recipe. A 128-token checkpoint cannot be loaded into a 256-token run.
2. Start with one epoch and watch the validation curve. Add a second only if it is still climbing.
3. Repeat the chosen compression, index format, and hybrid search on the new checkpoint.
4. Evaluate on CPU and compare with BM25 on this same setup. Also check that SciFact, NFCorpus, and FiQA improved over the Phase 2 winner. That gain reflects both the extra data and the longer chunks.

Optional data experiments, only if the scaled model falls short:

- A larger vocabulary: `prepare --vocab-size 16384 --out data/vocab16k`.
- A length-only check: `prepare --max-len 256 --max-articles 100000 --out data/len256`.

---

## Ship — export and verify

1. Export the final checkpoint with `export` into a bundle directory.
2. Load it through `FLIT_EMBED_MODEL_DIR` or `./model` and run `index-note` and `embed-query`.
3. Confirm that chunking matches training and that a query finds the note it should.
4. Measure CPU encode time, memory, and bundle size on the target VM.
5. Record the model id, version, data, recipe, and final scores.

Cleanup before release: remove unused hash tables from the export.

**Done when:** the exported bundle loads on the VM, passes the note-and-query check, and its accuracy, speed, and size are recorded.
