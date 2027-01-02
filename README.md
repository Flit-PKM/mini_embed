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
- **Serving matches training.** One structural chunk policy for `index-note`, dataprep, and eval ([CHUNKING.md](CHUNKING.md)).

---

## How I am running the science

The encoder is a **pipeline**—pieces of text, mix them, optionally blur locals first, go deeper, squash to one vector, normalize. Phase **1** changes **one** thing per train so I can blame or credit it ([REPORT_PHASE1.md](REPORT_PHASE1.md) is organized by pipeline stage; every section leads with **`float`** default). Phase **1.1** is an **8-run factorial** on a fixed winner stack (`convstem` + `relpos` + `pool-attn`, then conv/linear × default/wide × swiglu/no-ffn). Phase **2** tunes training and inference for **conv-w-sw** and locks settings before scale-up. That includes a JEPA pretrain comparison on **conv-w-sw** ([JEPA.md](JEPA.md)): self-supervised pretrain, then the existing contrastive `train --init` path, judged on the same harness. **Scale** retrains that lock on more data and 256-token chunks. The full plan is in [ROADMAP.md](ROADMAP.md).

I wrote up every Phase 1 knob in [ARCHITECTURES.md](ARCHITECTURES.md): what it is, why I tried it, how it changes the path from text to vector.

Phase 1 and Phase 1.1 are **trained and eval’d** on `data/` @128. Rankings: [REPORT_PHASE1.md](REPORT_PHASE1.md). Phase 1 headline: **wide** 0.455, **convstem** 0.450, **BM25** 0.590. Phase 1.1 headline: **conv-w-sw** 0.469, **linear-w-sw** 0.464, **conv-w-nf** 0.455.

---

## Where things stand

**Done (for now)**

- Phase 1 train + CPU eval + rank (`accuracy_from_eval.py --same-harness-only`).
- Phase 1.1 train + CPU eval. Rankings are in [REPORT_PHASE1.md](REPORT_PHASE1.md#phase-11--combinations).
- Phase 2 **E2** (JEPA → contrastive FT): **0.459** vs E1 **0.469**; **E3** (pretrain only): **0.006** — [REPORT_PHASE2.md](REPORT_PHASE2.md).

**Next**

- **Phase 2** — **2a–2d** on **conv-w-sw**; default **2b** is E1-style train on ~2M pairs unless a revised JEPA beats E1 on screening ([ROADMAP.md](ROADMAP.md)). New contrastive pairs (drop Wikipedia-made train queries): [DATASET_V2.md](DATASET_V2.md).
- **Scale** the locked winner on ~4–5M pairs ([SCALE.md](SCALE.md)), then export and ship it.

**Not the focus of this page**

- Score tables and “who won” narratives → [REPORT_PHASE1.md](REPORT_PHASE1.md), Phase 2 → [REPORT_PHASE2.md](REPORT_PHASE2.md).
- Copy-paste commands → [RUNBOOK.md](RUNBOOK.md).

---

## Phase cheat sheet

| Phase | Question in my head |
| --- | --- |
| **1** | If I change only *this* part of the pipeline, does accuracy move on the standard harness? |
| **1.1** | Fixed winner stack + 2×2×2 sweep (mixer, width, FFN)—does synergy beat singles? |
| **2** | On **conv-w-sw**, do JEPA + training/inference tweaks beat the Phase 1.1 baseline (0.469)? |
| **Scale** | Same stack, bigger snapshot—does it hold up at 256 tokens? |

---

## Index (other notebooks in this repo)

| | |
| --- | --- |
| [ARCHITECTURES.md](ARCHITECTURES.md) | Pipeline story + every Phase 1 variant |
| [PHASES.md](PHASES.md) | Accuracy formula, phases, ship recipe |
| [REPORT_PHASE1.md](REPORT_PHASE1.md) | Phase 1 and Phase 1.1 results |
| [REPORT_PHASE2.md](REPORT_PHASE2.md) | Phase 2 results (partial) |
| [JEPA.md](JEPA.md) | Phase 2 JEPA pretrain spec |
| [DATASET_V2.md](DATASET_V2.md) | Plan for new contrastive train pairs (depends on PR #5) |
| [SCALE.md](SCALE.md) | Prod-length harness |
| [RUNBOOK.md](RUNBOOK.md) | Commands |
| [ROADMAP.md](ROADMAP.md) | Plan to the shipped model |

`src/mini_embed/` — implementation. `uv run pytest` / `./scripts/check.sh` when I touch core code.

---

## License

Wikipedia CC-BY-SA; other datasets per Hugging Face licenses.