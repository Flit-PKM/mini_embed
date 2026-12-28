# Production model report (Phase 2)

Follow-up to the **research comparison** in [REPORT.md](REPORT.md). Phase 1 trained single-flag ablations on 100k Wikipedia articles and `max_len` 128. Phase 2 ships **three SKUs** built from **combined** architectures on `data/prod-len256`. Operational commands and traceability are in [PRODUCTION.md](PRODUCTION.md).

Seed 42, 200k-article Wikipedia sample, 980,467 training pairs, **`max_len` 256**, 2 float epochs (AdamW, weight decay 0.01), then full-epoch ternary QAT on standard and wide. Scores come from test eval reports in `artifacts/prod-*-eval.json`. Single seed, one data snapshot.

The question for Phase 2 is **accuracy-first retrieval** on the scaled snapshot: which combined encoder (and hybrid retrieval path) to ship, not which single ablation wins on value. BM25 remains the lexical reference and is not given a value score.

## Value score

Same definition as the research report so Phase 1 and Phase 2 numbers are comparable in formula (not necessarily in absolute scores, because `max_len` and pair mix differ):

```text
accuracy = (
  Wikipedia title recall@10
  + 2 * Wikipedia rare recall@10
  + SciFact nDCG@10
  + NFCorpus nDCG@10
) / 5

cost = encode_p50_ms * ship_bytes

value = accuracy / sqrt(cost)
```

This report normalizes **value** to **prod-standard-ternary** = 1.00. Rare recall is 40% of accuracy; title, SciFact, and NFCorpus are 20% each. Encode time and shipped size enter through the square root. Search latency and index bytes are reported separately and are not in the value score.

Production training saves the best checkpoint on **val** score `0.4 × title + 0.6 × rare` (see `train.py`). Test rankings below use held-out Wikipedia and BEIR only.

## What each SKU changes

All SKUs use the sphere encoder, attention mixer, shared query/document weights, rare-token training pairs, batch 64, and `data/prod-len256`.

| name | description |
| --- | --- |
| prod-standard | **conv-stem** plus **relative positions**: local depthwise conv before sphere blocks, learned relative attention bias. 4 layers, width 256. Shipped as **packed ternary** after float pretrain. |
| prod-wide | Same stem and rel-pos on a **wide** tower: 6 layers, width 384. Shipped as **packed ternary** when QAT matches float. |
| prod-hybrid | Same as standard plus a **sparse lexical head** (8192-d vocabulary channel). Dense eval uses the vector only; the ship path uses **hybrid scoring** at index time (`sparse-weight` 0.3 in the measured eval). |
| BM25 | Lexical ranking on the same truncated text as the embedder (`max_len` 256). Not a trained model. |

These combinations were **inferred** from Phase 1 winners (conv-stem, relpos, wide, sparse hybrid); they were not part of the single-change research grid.

## Ranking

Ship checkpoints and test encode device:

| rank | model | value | accuracy | title R@10 | rare R@10 | SciFact | NFCorpus | encode p50 ms | ship |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | prod-standard-ternary | 1.00 | 0.608 | 0.964 | 0.782 | 0.347 | 0.164 | 1.82 | 5.38M |
| 2 | prod-wide-ternary | 0.52 | 0.621 | 0.971 | 0.807 | 0.356 | 0.165 | 3.23 | 11.5M |
| 3 | prod-hybrid, hybrid @0.3 | 0.49 | 0.628 | 0.968 | 0.815 | 0.377 | 0.164 | 2.05 | 21.4M |
| — | BM25 | — | 0.768 | 0.991 | 0.976 | 0.605 | 0.291 | — | — |

prod-hybrid **dense-only** (no sparse mix at search): accuracy 0.581, title 0.956, rare 0.763, SciFact 0.280, NFCorpus 0.144, encode p50 1.72 ms — not ranked as the ship row because the SKU is defined with hybrid retrieval.

## How to read the ranking

**prod-standard-ternary is the default ship embedder.** It has the best value (1.00) because the bundle is 5.38M and encode p50 is 1.82 ms on CPU. Accuracy 0.608 is the highest among the three when cost is included; raw accuracy is slightly below prod-hybrid hybrid.

**prod-wide-ternary buys accuracy, not value.** Weighted accuracy 0.621 is highest among dense ternary SKUs: title 0.971, rare 0.807, SciFact 0.356. Cost is 3.23 ms and 11.5M ship, so value is 0.52. Use when BEIR and rare matter more than bundle size.

**prod-hybrid is the accuracy-first retrieval system.** Hybrid @0.3 reaches accuracy 0.628, rare 0.815, and SciFact 0.377 — best test scores in this phase. Value is 0.49 because the model ships at 21.4M float and Wikipedia search uses a **1.89G** index with search p50 **130 ms** on 55,971 chunks. The lexical channel is what moves Wikipedia rare toward BM25.

**Combinations met the Phase 2 hypotheses.** conv-stem + rel-pos beat Phase 1 conv-stem on weighted accuracy (0.569 → 0.608) and rare (0.724 → 0.782) at a larger corpus and longer context. SciFact on wide rose vs Phase 1 wide (0.333 → 0.356). Hybrid beat Phase 1 sparse hybrid on rare (0.748 → 0.815) and SciFact (0.360 → 0.377). Ternary QAT on combined encoders stayed within about 1–2 points of float on val.

## Lexical baseline

BM25 still leads every scored task at `max_len` 256 on prod Wikipedia test:

| system | title R@10 | rare R@10 | SciFact nDCG@10 | NFCorpus nDCG@10 | accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.991 | 0.976 | 0.605 | 0.291 | 0.768 |
| prod-hybrid, hybrid @0.3 | 0.968 | 0.815 | 0.377 | 0.164 | 0.628 |
| prod-wide-ternary | 0.971 | 0.807 | 0.356 | 0.165 | 0.621 |
| prod-standard-ternary | 0.964 | 0.782 | 0.347 | 0.164 | 0.608 |

BEIR and Wikipedia use the same tokenizer truncation as the embedder, then BM25 word tokenization. Dense and hybrid models have not closed the gap to BM25 on rare or BEIR.

## Retrieval variants

Only prod-hybrid changes scoring after encoding. The sparse head is trained with the same conv-stem + rel-pos stack; search mixes dense cosine with the sparse vector.

| variant | title R@10 | rare R@10 | SciFact | NFCorpus | search p50 ms | index bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prod-hybrid, dense only | 0.956 | 0.763 | 0.280 | 0.144 | 82.9 | 57.3M |
| prod-hybrid, sparse-weight 0.3 | 0.968 | 0.815 | 0.377 | 0.164 | 130.1 | 1.89G |
| prod-standard-ternary, float32 index | 0.964 | 0.782 | 0.347 | 0.164 | 82.8 | 57.3M |

Hybrid search is slower and much larger because each chunk stores an 8192-d sparse vector. The gain is Wikipedia rare and SciFact, not NFCorpus. Tuning `sparse-weight` on val (script: `scripts/prod_sparse_weight_sweep.py`) was not fully run on test; eval used 0.3 to match the Phase 1 hybrid experiment.

## Comparison to Phase 1 research

Absolute scores are not directly comparable: Phase 1 used 128-token truncation and 100k articles; Phase 2 uses 256 tokens and 200k articles. Directional moves on the same metric columns:

| metric | Phase 1 best (research) | Phase 2 prod (ship SKU) | notes |
| --- | ---: | ---: | --- |
| weighted accuracy | 0.569 (conv-stem) | 0.608 (standard-ternary) | combined arch + scale |
| rare R@10 | 0.724 (conv-stem) | 0.815 (hybrid @0.3) | hybrid retrieval |
| SciFact nDCG@10 | 0.333 (wide) | 0.377 (hybrid @0.3) | wide ternary 0.356 |
| ship bytes | 5.38M (ternary-full) | 5.38M (prod-standard-ternary) | same pack path |

Phase 1 **hash** still wins on value (3.00 at 128 tokens) but trades away rare and title accuracy; it was not carried into production SKUs.

## Rare slices and context

On prod-standard-ternary test, rare recall by slice (prod Wikipedia):

| slice | recall@10 | n |
| --- | ---: | ---: |
| token in first chunk | 0.793 | 5277 |
| token in later chunk | 0.146 | 48 |
| token absent from body | 0.255 | 55 |

Longer `max_len` and more data improved headline rare recall, but **later** and **absent** slices remain weak. That matches Phase 1: most rare queries hit the first chunk.

## Training summary

| SKU | float steps | ternary steps | val title / rare (best) |
| --- | ---: | ---: | --- |
| prod-standard | 30,638 | 15,320 | 0.967 / 0.760 |
| prod-wide | 30,638 | 15,320 | 0.973 / 0.785 |
| prod-hybrid | 30,638 | — | 0.955 / 0.730 |

Data: `artifacts/prod-standard/best`, etc. Eval: CPU packed load for ternary SKUs. Wikipedia test pool: 9,957 title queries, 5,380 rare queries, 55,971 chunks.

## Conclusion

For **default embedding** (small ship, good value): **prod-standard-ternary**. For **maximum dense accuracy** without hybrid index cost: **prod-wide-ternary**. For **best measured retrieval** when index size and search latency are acceptable: **prod-hybrid** with sparse hybrid scoring.

None of the SKUs replace BM25 on this eval snapshot. The practical ceiling for learned retrieval here is hybrid @0.3; lexical search still leads rare and BEIR.

Limitations: one seed, first-N Wikipedia sample, brute-force search, single hybrid weight on test, Phase 1 and Phase 2 not matched on truncation for strict A/B.

## Bottlenecks

**Accuracy.** BM25 accuracy 0.768 vs best prod 0.628 (hybrid). Rare slices outside the first chunk stay near random. NFCorpus barely moves vs Phase 1 despite longer context.

**Index and search.** Hybrid Wikipedia index ~1.89G; search p50 ~130 ms on 55k chunks. Dense ternary index ~57M; search ~83 ms.

**Ship.** Wide ternary is 11.5M and slower to encode. Hybrid ships float at 21.4M because sparse retrieval was not validated after QAT.

**Measurement.** One machine CPU latency; encode p50 for hybrid eval used CUDA for accuracy pass in one report — latency block is still CPU from the harness probe.

## Potential next steps

Carried over from the research report, narrowed to production:

- BM25 + dense score fusion without full 8192-d sparse storage.
- Top-k sparse features per chunk to shrink hybrid indexes.
- `sparse-weight` sweep on val; optional vocab 16384 if rare plateaus.
- Hard negatives and BEIR-aware checkpoint selection after data scale-ups.
- Ternary QAT on prod-hybrid only if dense–sparse alignment is revalidated.

## Sources

- prod-standard: `artifacts/prod-standard-eval.json` (ckpt `artifacts/prod-standard-ternary/best`)
- prod-wide: `artifacts/prod-wide-eval.json` (ckpt `artifacts/prod-wide-ternary/best`)
- prod-hybrid dense: `artifacts/prod-hybrid-dense-eval.json`
- prod-hybrid retrieval: `artifacts/prod-hybrid-eval.json` (`sparse-weight` 0.3)
- Training: `artifacts/prod-standard/train_stats.json`, `artifacts/prod-wide/train_stats.json`, `artifacts/prod-hybrid/train_stats.json`
- Data manifest: `data/prod-len256/manifest.json`
- BM25 BEIR cache (len 256): `data/prod-len256/bm25_beir_scifact.json`, `data/prod-len256/bm25_beir_nfcorpus.json`
- Phase 1 baselines: [REPORT.md](REPORT.md)