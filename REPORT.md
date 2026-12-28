# Model comparison report

## Research phase (Phase 1)

This document is the **research-phase** report: single architectural changes on a shared harness, not the production ship list. Production SKUs and commands are in [PRODUCTION.md](PRODUCTION.md).

Seed 42, 100k-article Wikipedia sample, 924,604 training pairs, **`max_len` 128**. Scores come from the test eval reports in `artifacts/*-eval.json`. This is a single-seed comparison on one data snapshot, not a multi-seed study.

The question is which trained model returns the most retrieval for its cost, with accuracy weighted above speed and size. BM25 is the lexical reference. It is not given a value score, because the eval reports do not measure a comparable encode path or model bundle for it.

## Value score

Value is retrieval accuracy divided by a square-root cost:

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

The table reports value relative to the float sphere baseline, so float = 1.00. Accuracy keeps full weight. Inside accuracy, rare recall counts twice: it is 40% of the accuracy score, and title, SciFact, and NFCorpus are 20% each. Encode time and shipped size each enter through the square root, so a cost change moves the score less than the same proportional accuracy change. Doubling accuracy doubles value. Doubling encode time, or doubling shipped size, lowers value by about 29% if accuracy stays the same.

Rare recall is a harder Wikipedia query. The query is one uncommon title word, and the relevant documents are chunks of that same article. It is still in-domain Wikipedia retrieval. Cross-topic accuracy in this report is SciFact and NFCorpus: those sets are eval-only, and they sit outside the Wikipedia training domain. Rare is weighted higher because title recall can look strong while a single distinctive word still fails.

Lead recall is left out. The lead query is the first sentence of the same lead window, so it is a smoke test. Search latency is also left out of the cost: most float32 indexes land near 82 ms p50 on the 67,547-chunk Wikipedia test set, because that cost is the shared brute-force search. The hash run recorded 3.4 ms search p50; that figure is not used in the value score until it is remeasured on its own.

Untrained is a floor, not a candidate. Index and hybrid runs change retrieval after encoding, so they are reported separately.

A higher value score is not automatically the ship choice. A large cost drop can still outweigh a moderate accuracy drop. The component columns stay in the table for that reason.

## What each run changes

Unless noted, a run keeps the default float sphere encoder: 4 layers, width 256, attention mixer, learned absolute positions, shared query/document weights, batch 64, Adam, and the full pair set.

| name | description |
| --- | --- |
| float | Default sphere encoder. Attention mixes tokens, each block stays on the unit sphere, and one shared encoder embeds queries and documents. |
| no-sphere | Same encoder with ordinary RMSNorm residuals. Only the final pooled vector is normalized. This is the conventional residual control. |
| ternary | Starts from the float checkpoint and trains encoder linear layers with ternary weights for 3,611 steps, about a quarter epoch. The export is a packed 5.38M bundle. |
| ternary-full | The same ternary training continued for 13,956 steps, close to a full epoch. |
| hash | No transformer blocks. Token ids and neighboring token pairs are hashed into embeddings, then mean-pooled. |
| conv | Replaces attention with a depthwise convolution of width 3 plus a pointwise linear mix. |
| linear | Replaces softmax attention with linear attention: queries and keys are mapped through ELU+1, then combined without a full attention matrix. |
| relpos | Keeps attention and adds a learned relative-position bias for each head. |
| convstem | Adds a depthwise convolution stem before the sphere blocks, so nearby tokens are mixed before attention. |
| loops2 | Runs the same 4 sphere blocks twice, with shared weights. |
| wide | Larger sphere encoder: 6 layers, width 384, about 11.5M parameters. |
| asymmetric | Separate query and document encoders, about twice the parameters and shipped size. |
| sparse | Adds a lexical head that scores vocabulary tokens. The ranked row uses the dense vector only. The hybrid row later mixes in that sparse vector. |
| matryoshka | Trains the contrastive loss on the full 256-d vector and on 64-d and 128-d prefixes, so a shorter vector can still be used. |
| adamw | Same float encoder, trained with AdamW and weight decay 0.01 instead of Adam. |
| bs256 | Same float encoder, batch size 256. One epoch is 3,611 steps instead of 14,446. |
| queue | Adds a queue of 4,096 recent document vectors as extra negatives. |
| no-rare | Same float encoder, trained without the rare-token Wikipedia pairs. |
| untrained | The default architecture with random weights. A floor, not a candidate. |
| BM25 | Lexical ranking over the same queries and documents. Not a trained embedder. |

## Ranking

| rank | model | value | accuracy | title R@10 | rare R@10 | SciFact | NFCorpus | encode p50 ms | ship |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | hash | 3.00 | 0.481 | 0.823 | 0.570 | 0.299 | 0.143 | 0.19 | 17.0M |
| 2 | ternary-full | 2.08 | 0.533 | 0.911 | 0.650 | 0.303 | 0.149 | 1.53 | 5.38M |
| 3 | ternary | 1.96 | 0.526 | 0.901 | 0.636 | 0.308 | 0.151 | 1.69 | 5.38M |
| 4 | convstem | 1.07 | 0.569 | 0.952 | 0.724 | 0.285 | 0.159 | 1.69 | 21.2M |
| 5 | matryoshka | 1.06 | 0.519 | 0.899 | 0.632 | 0.294 | 0.140 | 1.42 | 21.2M |
| 6 | conv | 1.05 | 0.529 | 0.906 | 0.639 | 0.313 | 0.150 | 1.75 | 18.1M |
| 7 | adamw | 1.04 | 0.527 | 0.900 | 0.638 | 0.307 | 0.150 | 1.51 | 21.2M |
| 8 | sparse | 1.04 | 0.526 | 0.897 | 0.639 | 0.307 | 0.150 | 1.51 | 21.2M |
| 9 | bs256 | 1.03 | 0.514 | 0.891 | 0.621 | 0.297 | 0.140 | 1.47 | 21.2M |
| 10 | relpos | 1.02 | 0.545 | 0.930 | 0.666 | 0.306 | 0.156 | 1.68 | 21.2M |
| 11 | float | 1.00 | 0.520 | 0.897 | 0.627 | 0.301 | 0.149 | 1.60 | 21.2M |
| 12 | no-rare | 0.98 | 0.481 | 0.875 | 0.547 | 0.289 | 0.146 | 1.43 | 21.2M |
| 13 | no-sphere | 0.91 | 0.465 | 0.869 | 0.574 | 0.203 | 0.107 | 1.54 | 21.2M |
| 14 | linear | 0.91 | 0.533 | 0.910 | 0.652 | 0.298 | 0.154 | 2.05 | 21.2M |
| 15 | loops2 | 0.79 | 0.525 | 0.904 | 0.639 | 0.296 | 0.150 | 2.59 | 21.2M |
| 16 | queue | 0.66 | 0.343 | 0.680 | 0.384 | 0.171 | 0.094 | 1.57 | 21.2M |
| 17 | asymmetric | 0.66 | 0.476 | 0.853 | 0.582 | 0.240 | 0.122 | 1.55 | 42.3M |
| 18 | wide | 0.55 | 0.556 | 0.931 | 0.673 | 0.333 | 0.167 | 2.82 | 45.9M |
| — | untrained | 0.16 | 0.083 | 0.085 | 0.080 | 0.112 | 0.055 | 1.60 | 21.2M |
| — | BM25 | — | 0.741 | 0.993 | 0.961 | 0.522 | 0.271 | — | — |

AdamW and sparse both round to 1.04. AdamW is slightly ahead on the unrounded score. No-sphere and linear both round to 0.91. No-sphere is slightly ahead. Queue and asymmetric both round to 0.66. Queue is slightly ahead.

## How to read the ranking

**Hash still has the highest value score, 3.00.** It encodes in 0.19 ms and ships 17.0M. Accuracy is lower than float, 0.481 versus 0.520, mostly from Wikipedia title and rare recall. BEIR stays close to float. Doubling the rare weight leaves hash first, because the encode-time drop is still large.

**Ternary-full is the best value among models that keep float-level retrieval.** Accuracy is 0.533, encode p50 is 1.53 ms, and the shipped bundle is 5.38M. Value is 2.08. The shorter ternary run is next at 1.96, with a slightly higher SciFact score and a slower encode.

**Most float-sized encoders sit near 1.00.** Conv-stem, Matryoshka, conv, AdamW, sparse, batch 256, and relative positions edge above float. Conv-stem rises to fourth because it has the best dense rare recall, 0.724, and the best accuracy in that group, 0.569. Relative positions are more accurate than float and slightly slower, so value is 1.02.

**Wide has strong accuracy and lower value.** Accuracy 0.556 is the second-best dense encoder result, behind conv-stem. Cost is 2.82 ms and 45.9M, so value falls to 0.55. The accuracy weight keeps that drop smaller than under the unweighted cost formula, where wide scored 0.28.

**Sphere internals still matter.** No-sphere value is 0.91, below float, because BEIR drops to SciFact 0.203 and NFCorpus 0.107 at the same size.

**No-rare falls further below float.** Rare recall 0.547 pulls accuracy to 0.481 and value to 0.98. Batch 256 stays slightly above float at 1.03 because its accuracy drop is smaller.

**Loops, asymmetric encoders, and the negative queue lose value.** Loops2 keeps near-float accuracy and encodes in 2.59 ms. Asymmetric doubles the shipped size. The queue run loses accuracy without a cost win.

## Lexical baseline

BM25 is ahead of every trained model on all four scored tasks:

| system | title R@10 | rare R@10 | SciFact nDCG@10 | NFCorpus nDCG@10 | accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.993 | 0.961 | 0.522 | 0.271 | 0.741 |
| best dense encoder, conv-stem | 0.952 | 0.724 | 0.285 | 0.159 | 0.569 |
| ternary-full | 0.911 | 0.650 | 0.303 | 0.149 | 0.533 |
| hash | 0.823 | 0.570 | 0.299 | 0.143 | 0.481 |

BEIR documents and queries are truncated with the same tokenizer and 128-token limit as the embedder, then scored with the same word tokenizer as Wikipedia BM25. The dense models are learning a retrieval space. On these evals they have not replaced lexical search.

## Retrieval variants

These runs keep a trained encoder and change the index or the score mix. They are not separate trained architectures, and they are not ranked by the encoder value score.

| variant | description |
| --- | --- |
| int8 index | Stores the float vectors as int8 codes with a per-vector scale. |
| binary + rescore | Ranks by binary Hamming distance, then rescoring the shortlist with the float vectors. |
| sparse hybrid | Adds the sparse lexical vector to the dense score with weight 0.3. |

| variant | title R@10 | rare R@10 | SciFact | NFCorpus | search p50 ms | index bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| float, float32 index | 0.897 | 0.627 | 0.301 | 0.149 | 82.3 | 69.2M |
| float, int8 index | 0.897 | 0.626 | 0.302 | 0.149 | 126.7 | 17.6M |
| float, binary + rescore | 0.820 | 0.553 | 0.286 | 0.141 | 11.4 | 71.3M |
| sparse hybrid, weight 0.3 | 0.954 | 0.748 | 0.360 | 0.173 | 140.9 | 2.28G |

Int8 keeps float accuracy and shrinks the Wikipedia index, with a slower search in this implementation. Binary search is faster and loses recall. Sparse hybrid is the closest trained system to BM25 on Wikipedia and BEIR, and it still trails BM25. Its index is large because the sparse channel stores an 8192-d vector per chunk, and search is slower. Hybrid search is a retrieval-system result, not evidence that the dense encoder alone has closed the lexical gap.

## Conclusion

On this value score, hash ranks first because it is much cheaper to encode, even after accuracy is weighted above speed and size and rare recall is counted twice. Ternary-full ranks second and is the best value among models that keep retrieval near the float sphere baseline, with a 5.38M bundle.

Wide, asymmetric, and loops2 buy little or no accuracy for a clear cost increase. Conv-stem has the best dense accuracy after rare is weighted higher, and its value still sits near 1.07 because size stays the same.

Do not treat any of these dense models as a replacement for BM25 on the current evals. The next accuracy work has to move BEIR and rare-token retrieval, not only Wikipedia title recall.

The comparison is limited by one seed, the first-N Wikipedia sample, 128-token truncation, and CPU latency measured on one machine. The value score ranks this table. It does not replace the component numbers.

## Larger-data projections

These are projections from the current runs, not measured larger-data results. The float baseline trained 924,604 pairs for 14,446 steps in about 21 minutes on the local GPU. The wide run took about 41 minutes, hash about 2.5 minutes, and ternary-full about 20 minutes. With the same batch size of 64, train time should grow roughly with pair count.

| data change | pair count, projected | float train time, projected | what it tests |
| --- | ---: | ---: | --- |
| current snapshot | 0.92M | 21 min, measured | current ranking |
| fill MS MARCO to the 200k cap | about 1.05M | about 24 min | more supervised retrieval pairs |
| `wiki200k` | about 1.15M if Wikipedia pairs scale with articles | about 26 min | more in-domain articles |
| 2× current pairs | about 1.85M | about 42 min | whether one epoch is data-limited |
| 10× current pairs | about 9.2M | about 3.5 h | whether BEIR and rare recall move |

Wikipedia is only part of the current mix: about 231k of the 925k pairs. Doubling Wikipedia articles does not double the whole training set. MS MARCO kept 75,719 train pairs against a 200k cap, so that source still has unused headroom inside the current prepare flags.

A larger set can change the ranking. Hash and ternary-full win value today partly because the models are small and the data is limited. If more pairs lift wide or conv-stem accuracy more than they lift the small models, value can move even if cost stays the same. That has to be measured. This report does not project a SciFact or NFCorpus score for a larger run.

Search cost will also grow with the corpus. The current Wikipedia test index has 67,547 chunks and about 82 ms search p50 for most float32 models. Brute-force search is roughly linear in chunk count, so a much larger note or Wikipedia index will hit search latency before encode latency.

## Potential improvements

The current ranking says architecture tweaks moved Wikipedia more than BEIR. The next gains are more likely to come from data, truncation, and retrieval mix than from another small encoder variant.

- Train longer or on more pairs before adding capacity. The float and ternary-full runs are one epoch. Batch 256 used fewer steps and did not win.
- Fill the unused MS MARCO cap, then try `wiki200k`. Those are the prepared scale-ups already in the runbook.
- Raise `max_len` from 128 to 256 for BEIR. Current BEIR scores see only the first 128 tokens of each document.
- Try vocab 16384 if rare-token recall stays weak. The current BPE vocab is 8192.
- Keep rare-token pairs. Dropping them lowered rare recall from 0.627 to 0.547.
- Use the sparse hybrid only as a retrieval experiment. It is the closest trained system to BM25, and its index is 2.28G.
- Add hard negatives only after the larger-data runs. The current loss uses in-batch negatives. The 4096 queue run collapsed, so a queue is not the first negative-sampling change to retry.
- Write a ternary CPU kernel only if encode latency becomes the bottleneck. Packed ternary already matches float accuracy and cuts ship size; it does not currently make encode much faster.

### Hybrids, combinations, and simplifications

The ranking trains one change at a time. The next useful runs are mixes of the pieces that already helped, plus simpler models that drop unused parts. Sparse hybrid, binary rescore, the int8 index, and the Matryoshka prefixes are already measured. The rest of this section is an untested shortlist, ordered by what the current numbers suggest.

#### Hybrid retrieval

BM25 still leads every scored task. A hybrid keeps lexical matches while the dense encoder covers paraphrases.

Already measured:

- Sparse hybrid, weight 0.3: title recall 0.954, rare recall 0.748, SciFact 0.360, NFCorpus 0.173. This is the closest trained system to BM25. The index is 2.28G and search p50 is 141 ms, because each chunk stores an 8192-d sparse vector.
- Binary search plus float rescore: search p50 11.4 ms, with lower recall.
- Int8 index: float accuracy, smaller Wikipedia index, slower search in this implementation.

Untested hybrids worth trying:

- Mix the dense score with the existing truncated BM25 score. That reuses the lexical baseline already in the eval and stores no extra sparse vector.
- Keep the learned sparse head, but store only the top sparse weights per chunk. The current 2.28G index is the cost of the full 8192-d channel.
- Two-stage search: BM25 or hash retrieves a shortlist, then a sphere encoder rescores it. Hash encode is 0.19 ms, and its BEIR scores are already close to float, so it is a cheap first stage. The sphere rescore is the accuracy stage.
- Hash plus BM25. Hash is weaker on Wikipedia title and rare recall, which is where BM25 is strongest: title 0.823 versus 0.993, rare 0.570 versus 0.961.

These are retrieval-system results. Report them beside the encoder ranking, the same way the current sparse hybrid is reported.

#### Combinations

The single-change runs that moved accuracy without a large cost increase are conv-stem, relative positions, the conv mixer, and ternary-full. Combinations of those are the first grid to try.

| candidate | why the current runs suggest it |
| --- | --- |
| conv-stem + relative positions | Conv-stem has the best Wikipedia recall in the float-sized group: title 0.952, rare 0.724. Relative positions also beat float on Wikipedia, 0.930 and 0.666, and keep SciFact at 0.306. |
| ternary on conv-stem or relpos | Ternary-full keeps float-level retrieval and ships 5.38M. If the Wikipedia gain survives ternarization, value can rise with a small bundle. |
| conv mixer + ternary | Conv already ships 18.1M and scores SciFact 0.313, the best dense SciFact among the small mixers. Ternary would shrink that bundle further. |
| conv-stem + sparse hybrid | Conv-stem already lifts Wikipedia. The sparse mix is what currently closes part of the BM25 gap. |
| Matryoshka + ternary | The 128-d Matryoshka prefix keeps title recall 0.869 and rare recall 0.587, with a half-size index. Ternary would shrink the model file as well. |
| hash first stage + sphere rescore | Hash is cheap. The sphere encoder is more accurate on Wikipedia. |

Leave asymmetric towers, loops2, the 4096 queue, and no-sphere out of the first combination grid. Those already lost value or accuracy as single changes.

Wide plus a lexical channel is a later accuracy experiment. Wide is the best dense BEIR model, SciFact 0.333 and NFCorpus 0.167, and it is already expensive. Combine it with a hybrid only if the goal is accuracy over value.

#### Simplifications

Several current models carry unused or weakly used parts.

- Hash still ships unused token and position tables. The hash checkpoint stores `tok.weight` at 8.39M, `pos.weight` at 0.13M, and `hash_embed.weight` at 8.39M. The forward path uses only the hash table. Dropping the unused tables would cut the 17.0M bundle by about half, and the hash scores stay the same if only the export changes.
- Hash has no linear mixer layers. The current ternary export packs linear weights, so a smaller hash ship path is table cleanup and int8 embeddings.
- Matryoshka 128-d is a usable shorter vector: title 0.869, rare 0.587, index 34.6M versus 69.2M. The 64-d prefix drops further, to title 0.769 and rare 0.486, so 128-d is the prefix to keep.
- The conv mixer is a simpler block than attention and already matches float-level accuracy at 18.1M. If a later run needs a smaller transformer-style encoder, conv is the measured starting point.
- Leave the sparse head off unless the hybrid score is used. Dense-only sparse is near float, title 0.897 and SciFact 0.307, so the extra head does not help the ranked encoder row.
- Keep shared query and document weights. The dual-tower asymmetric run doubled ship size to 42.3M and lowered accuracy.
- Keep sphere residuals. The no-sphere control is weaker on BEIR at the same size.
- A 2-layer or 128-d sphere encoder is an untested smaller model. Wide showed that extra capacity helps BEIR and hurts value, so the cheaper direction is fewer layers or a shorter vector, measured against hash and ternary-full.

If hash remains the value leader, the first simplification to ship is dropping the unused hash tables. The first combination to train is conv-stem with relative positions, then ternary on whichever of those keeps the Wikipedia gain.

## Bottlenecks

**Accuracy.** BM25 still leads every scored task. Float rare recall is 0.627, and the rare slices are much weaker when the token is not in the first chunk: 0.275 if it appears later, 0.188 if it is absent from the body. SciFact 0.301 and NFCorpus 0.149 are far from BM25 0.522 and 0.271.

**Data.** One epoch on under a million pairs, a first-N Wikipedia sample, and a partial MS MARCO draw. Checkpoint selection uses 512 Wikipedia title queries, not BEIR.

**Context.** Every document is cut to 128 tokens. Long BEIR documents lose the rest of the text before either the embedder or the truncated BM25 baseline sees it.

**Search.** Exact cosine over 67k chunks is already about 82 ms p50. Int8 shrinks the index and was slower in this implementation. Binary search is faster and loses recall. Hybrid search is slower still.

**Ship path.** Ternary reduces size, not the matmul. CPU encode is already about 1.5 ms for the sphere models, so encode is not the interactive bottleneck on the current index. Search is.

**Measurement.** One seed, one machine, and CPU latency that moved by a few tenths of a millisecond across repeated evals. Small value gaps near 1.00 are not reliable wins.

## Sources

- Float baseline: `artifacts/float-eval.json`
- Ternary candidates: `artifacts/ternary-full-eval.json`, `artifacts/ternary-eval.json`
- Other encoder runs: `artifacts/nosphere-eval.json`, `artifacts/wide-eval.json`, `artifacts/convstem-eval.json`, `artifacts/relpos-eval.json`, `artifacts/linear-eval.json`, `artifacts/conv-eval.json`, `artifacts/loops2-eval.json`, `artifacts/matryoshka-eval.json`, `artifacts/sparse-eval.json`, `artifacts/float-adamw-eval.json`, `artifacts/asymmetric-eval.json`, `artifacts/float-bs256-eval.json`, `artifacts/hash-eval.json`, `artifacts/float-no-rare-eval.json`, `artifacts/float-queue-eval.json`, `artifacts/untrained-eval.json`
- Retrieval variants: `artifacts/float-int8-eval.json`, `artifacts/float-binary-eval.json`, `artifacts/sparse-hybrid-eval.json`
- BM25 BEIR cache: `data/bm25_beir_scifact.json`, `data/bm25_beir_nfcorpus.json`

## Production follow-up (Phase 2)

Phase 2 trains **three SKUs** on `data/prod-len256` (200k articles, `max_len` 256) using **combinations** justified by the research ranking above. Full pipeline, traceability, and acceptance gates: [PRODUCTION.md](PRODUCTION.md).

| SKU | Architecture | Ship |
| --- | --- | --- |
| prod-standard | conv-stem + rel-pos | ternary bundle when QAT passes tolerance |
| prod-wide | wide + conv-stem + rel-pos | ternary or float |
| prod-hybrid | conv-stem + rel-pos + sparse | float + hybrid index (`sparse-weight`) |

Hypotheses and research baselines are listed in PRODUCTION.md. After production evals complete, the table below compares **test** metrics on prod data vs the best **research** single-run baselines (different truncation: 128 vs 256).

| model | phase | title R@10 | rare R@10 | SciFact | NFCorpus | accuracy | value | encode p50 ms | ship |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| conv-stem (research) | 1 | 0.952 | 0.724 | 0.285 | 0.159 | 0.569 | 1.07 | 1.69 | 21.2M |
| wide (research) | 1 | 0.931 | 0.673 | 0.333 | 0.167 | 0.556 | 0.55 | 2.82 | 45.9M |
| sparse hybrid @0.3 (research) | 1 | 0.954 | 0.748 | 0.360 | 0.173 | — | — | 1.59 | 21.2M |
| prod-standard-ternary | 2 | 0.964 | 0.782 | 0.347 | 0.164 | 0.608 | 1.00 | 1.82 | 5.38M |
| prod-wide-ternary | 2 | 0.971 | 0.807 | 0.356 | 0.165 | 0.621 | 0.52 | 3.23 | 11.5M |
| prod-hybrid (hybrid @0.3) | 2 | 0.968 | 0.815 | 0.377 | 0.164 | 0.628 | 0.49 | 2.05 | 21.4M |

Prod test evals on `data/prod-len256`, `max_len` 256. Reports: `artifacts/prod-standard-eval.json`, `artifacts/prod-wide-eval.json`, `artifacts/prod-hybrid-eval.json`. **Value** normalized to prod-standard-ternary = 1.00 (same accuracy formula; rare counted twice).

**Phase 2 hypotheses (seed 42):** conv-stem + rel-pos on prod data beats research conv-stem on title/rare/accuracy (0.569 → **0.608** weighted accuracy). BEIR SciFact improved vs research wide (0.333 → **0.356**); NFCorpus flat (~0.165). prod-hybrid beats research sparse hybrid on rare (0.748 → **0.815**) and SciFact (0.360 → **0.377**). Ternary on combined encoders stayed within ~2 pt of float on val. BM25 still leads Wikipedia rare and BEIR at len 256.
