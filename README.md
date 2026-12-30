# mini_embed

*Lab notebook for a small embedding model I train from scratch—not a product readme.*

---

## North star

I want one **search fingerprint** per text chunk: a short list of numbers where nearness means “this passage fits this question.” The model should be **good enough to trust on real benchmarks**, **small enough to ship**, and **fast enough on CPU** for a cheap VM—not a datacenter GPU at query time.

I am not collecting random ablations. I am trying to **earn** a single encoder design (plus training recipe, plus optional weight compression) that still looks good after **hard checks**: Wikipedia title and rare-word retrieval, plus scientific/medical sets that were not in the training mix. **BM25** stays on the scoreboard so I do not confuse “neural” with “actually better than keywords.”

---

## Constraints I keep repeating

- **Same harness or no rank.** Phase 1 lives on `data/` with 128-token chunks. Scale retrains on longer chunks in [SCALE.md](SCALE.md)—that is deployment sizing, not a beauty contest against Phase 1 rows.
- **Accuracy first.** I define one composite score in [PHASES.md](PHASES.md); encode milliseconds and megabytes are noted beside runs but do not decide the winner.
- **Serving matches training.** Chunking and `index-note` / `embed-query` live in this repo so my app does not invent a second chunk policy.

---

## How I am running the science

The encoder is a **pipeline**—pieces of text, mix them, optionally blur locals first, go deeper, squash to one vector, normalize. Phase **1** changes **one** thing per train so I can blame or credit it ([REPORT.md](REPORT.md) is organized by pipeline stage; every section leads with **`float`** default). Phase **1.1** is an **8-run factorial** on a fixed winner stack (`convstem` + `relpos` + `pool-attn`, then conv/linear × default/wide × swiglu/no-ffn). Phase **2** tunes training and inference for the top 3–4 finalists and locks the one with the highest ceiling. That includes a JEPA pretrain comparison on the Phase 1.1 winner / finalists ([JEPA.md](JEPA.md)): self-supervised pretrain, then the existing contrastive `train --init` path, judged on the same harness. **Scale** retrains that lock on more data and 256-token chunks. The full plan is in [ROADMAP.md](ROADMAP.md).

I wrote up every Phase 1 knob in [ARCHITECTURES.md](ARCHITECTURES.md): what it is, why I tried it, how it changes the path from text to vector.

Phase 1 grid is **trained and eval’d** on `data/` @128. Rankings: [REPORT.md](REPORT.md#overall-ranking-all-single-flag-runs). Headline: **wide** (0.455 accuracy), **convstem** best ~21M class (0.450), **BM25** still 0.590.

---

## Where things stand

**Done (for now)**

- Phase 1 train + CPU eval + rank (`accuracy_from_eval.py --same-harness-only`).
- [REPORT.md](REPORT.md) Phase 1 tables (pipeline sections + overall ranking).

**In progress / next**

- **Phase 1.1** — `./scripts/train_phase1_1_combos.sh` → `artifacts/phase1_1/`; `./scripts/eval_phase1_1_combos.sh` ([PHASES.md](PHASES.md#phase-11-factorial-decision)).
- **Phase 2** — tune training, compression, and search for each of the top 3–4 finalists, including the JEPA pretrain comparison ([JEPA.md](JEPA.md)), then lock one ([ROADMAP.md](ROADMAP.md)).
- **Scale** the locked winner on ~4–5M pairs ([SCALE.md](SCALE.md)), then export and ship it.

**Not the focus of this page**

- Score tables and “who won” narratives → [REPORT.md](REPORT.md).
- Copy-paste commands → [RUNBOOK.md](RUNBOOK.md).

---

## Phase cheat sheet

| Phase | Question in my head |
| --- | --- |
| **1** | If I change only *this* part of the pipeline, does accuracy move on the standard harness? |
| **1.1** | Fixed winner stack + 2×2×2 sweep (mixer, width, FFN)—does synergy beat singles? |
| **2** | After tuning each finalist (and the JEPA pretrain comparison), which one has the highest ceiling? |
| **Scale** | Same stack, bigger snapshot—does it hold up at 256 tokens? |

---

## Index (other notebooks in this repo)

| | |
| --- | --- |
| [ARCHITECTURES.md](ARCHITECTURES.md) | Pipeline story + every Phase 1 variant |
| [PHASES.md](PHASES.md) | Accuracy formula, phases, ship recipe |
| [REPORT.md](REPORT.md) | Phase 1 results (single-flag grid) |
| [JEPA.md](JEPA.md) | Phase 2 JEPA pretrain spec |
| [SCALE.md](SCALE.md) | Prod-length harness |
| [RUNBOOK.md](RUNBOOK.md) | Commands |
| [ROADMAP.md](ROADMAP.md) | Plan to the shipped model |

`src/mini_embed/` — implementation. `uv run pytest` / `./scripts/check.sh` when I touch core code.

---

## License

Wikipedia CC-BY-SA; other datasets per Hugging Face licenses.