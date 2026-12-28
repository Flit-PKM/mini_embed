# mini_embed

A small text embedder built and trained in this repo. A text chunk goes in, one vector comes out, and search ranks chunks by cosine similarity.

The purpose is to find a useful embedding model under a tight budget: good enough retrieval, cheap CPU encoding, and a small shipped file. The project does this by training from scratch and comparing alternatives on the same data, rather than starting from MiniLM, BERT, or a distilled teacher.

Commands for prepare, train, eval, and search are in [RUNBOOK.md](RUNBOOK.md). The research ranking is in [REPORT.md](REPORT.md). Production SKUs (Phase 2 follow-up) are in [PRODUCTION.md](PRODUCTION.md).

## Purpose

The intended use is interactive search over short text chunks, including later note search. A candidate has to do four things:

1. Turn a chunk into one vector.
2. Keep that vector usable for cosine search.
3. Encode a query quickly on CPU.
4. Stay small enough to train and ship without a large pretrained backbone.

Accuracy alone is not the goal. A slower or larger model has to earn the extra cost. A smaller or faster model has to keep enough retrieval quality.

## Approach

Training, tokenization, and evaluation all live in this repo.

- The tokenizer is an in-repo byte-level BPE model, vocab 8192.
- The default encoder is a short bidirectional transformer: 4 layers, width 256, 4 heads, max 128 tokens, about 5.3M parameters.
- Token states are kept on the unit sphere inside the encoder. The pooled vector is L2-normalized, so search is a dot product.
- Training is contrastive: matching query and passage pairs are pulled together, and other pairs in the batch act as negatives.
- The float model is trained first. A second stage can ternarize the encoder weights and export a smaller packed bundle.
- Search in v1 is exact brute-force cosine over stored vectors.

The `--no-sphere` model is the conventional residual control. It uses ordinary normalization and is otherwise the same encoder. Other experiments change the mixer, positions, width, training recipe, or weight format. Each run is judged on the same held-out eval.

| name | what it changes |
| --- | --- |
| float | Default sphere encoder with attention and shared query/document weights. |
| no-sphere | Same encoder with ordinary residual norms. |
| ternary / ternary-full | Ternary encoder weights after float training; the full run trains longer. |
| hash | Hashed token and bigram embeddings, with no transformer blocks. |
| conv / linear | Convolution or linear attention in place of softmax attention. |
| relpos / conv-stem | Relative attention bias, or a local convolution before the blocks. |
| loops2 / wide | Two passes over shared blocks, or a 6-layer 384-d encoder. |
| asymmetric / sparse / matryoshka | Separate query and document towers, a lexical sparse head, or prefix-length training. |
| adamw / bs256 / queue / no-rare | Training recipe changes: optimizer, batch size, extra negatives, or no rare-token pairs. |

[REPORT.md](REPORT.md) describes each run in more detail.

Training data is public Hugging Face text: Wikipedia chunks and weak pairs, plus MS MARCO, Natural Questions, GooAQ, AllNLI, StackExchange, and Quora pairs. The current snapshot has 924,604 training pairs. BEIR SciFact and NFCorpus are eval-only. BM25 is the lexical baseline on the same queries, including BEIR after the same 128-token truncation used by the embedder.

## How models are compared

Each eval report records retrieval, CPU latency, and size.

| axis | what is measured |
| --- | --- |
| Wikipedia | Title, lead, and rare-token recall@10 on held-out articles |
| BEIR | SciFact and NFCorpus nDCG@10, truncated to 128 tokens |
| Speed | CPU encode p50 and encode-plus-search p50 |
| Size | Shipped model bytes and index bytes |

[REPORT.md](REPORT.md) turns those measurements into one value score: accuracy divided by the square root of CPU encode time times shipped size. Accuracy combines Wikipedia title recall, Wikipedia rare recall, SciFact nDCG@10, and NFCorpus nDCG@10, with rare recall counted twice. Accuracy is weighted above speed and size. The float sphere baseline is 1.00. Lead recall is omitted because the lead query repeats the lead window. BM25 is reported beside the models and is not given a value score.

Rare recall is a harder Wikipedia query: one uncommon title word, same article. Cross-topic accuracy here is SciFact and NFCorpus, which are eval-only and outside the Wikipedia training domain.

Research training saved checkpoints on Wikipedia **title** val R@10. Production training uses **0.4× title + 0.6× rare** val score. The ranking below uses held-out **test** reports.

## Research → production

[REPORT.md](REPORT.md) records Phase 1: one change per run on 100k Wikipedia / 128 tokens, value score, and BM25 as ceiling. [PRODUCTION.md](PRODUCTION.md) defines Phase 2: three combined architectures on `data/prod-len256`, accuracy-first, with ternary ship for the default embedder and a hybrid retrieval SKU.

## Result

On this seed, hash has the highest value score because it is much cheaper to encode. Ternary-full is the best value among models that keep retrieval near the float sphere baseline, and it ships 5.38M instead of 21.2M.

| model | value | title R@10 | rare R@10 | SciFact | NFCorpus | encode p50 ms | ship |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hash | 3.00 | 0.823 | 0.570 | 0.299 | 0.143 | 0.19 | 17.0M |
| ternary-full | 2.08 | 0.911 | 0.650 | 0.303 | 0.149 | 1.53 | 5.38M |
| ternary | 1.96 | 0.901 | 0.636 | 0.308 | 0.151 | 1.69 | 5.38M |
| conv-stem | 1.07 | 0.952 | 0.724 | 0.285 | 0.159 | 1.69 | 21.2M |
| float sphere | 1.00 | 0.897 | 0.627 | 0.301 | 0.149 | 1.60 | 21.2M |
| no-sphere | 0.91 | 0.869 | 0.574 | 0.203 | 0.107 | 1.54 | 21.2M |
| wide | 0.55 | 0.931 | 0.673 | 0.333 | 0.167 | 2.82 | 45.9M |
| BM25 | — | 0.993 | 0.961 | 0.522 | 0.271 | — | — |

The untrained encoder scores 0.16. Training is doing real work. Sphere residuals also matter: the no-sphere control is much weaker on BEIR at the same size.

Hash gives up Wikipedia recall for a large speed win. Conv-stem is the best dense Wikipedia model, including rare recall, and loses on SciFact. The wide encoder is the best dense BEIR model and is larger and slower, so its value falls to 0.55. None of the dense models reach BM25 on these evals. A sparse hybrid score gets closer, with Wikipedia title recall 0.954 and SciFact 0.360, and still trails BM25.

## Conclusion

If the choice is the highest value score, hash wins on this seed. If the choice also has to keep Wikipedia recall near the float baseline, ship the full-epoch ternary encoder. Keep the sphere encoder as the float training path. Do not replace it with the no-sphere control.

Do not treat the current dense models as a substitute for lexical search. BM25 still leads Wikipedia and both BEIR sets. The useful next step is better rare-token and BEIR retrieval, not another small Wikipedia title gain.

These numbers are one seed, one Wikipedia sample, and one machine. Use [REPORT.md](REPORT.md) for the method descriptions, full ranking, value-score definition, larger-data projections, retrieval variants, and the untested hybrid, combination, and simplification shortlist.

## Limits, projections, and bottlenecks

- The Wikipedia sample is the first N non-stub articles in a pinned stream, not a random draw.
- Comparison runs use seed 42 only.
- BEIR is truncated to 128 tokens, so long documents are only partly seen.
- Packed ternary inference still uses dense float matmul. The current win is size, not a ternary kernel.
- The float baseline trains in about 21 minutes. If train time stays linear in pair count, a 2× pair set is about 42 minutes and a 10× pair set is about 3.5 hours. Those are projections, not completed runs.
- The main accuracy bottleneck is the BM25 gap on rare tokens and BEIR. The main runtime bottleneck on the current index is brute-force search, not encode.
- Notes fine-tuning, a real ternary CPU kernel, ANN indexes, and a hybrid lexical channel are later options. Hybrid search is a retrieval-system choice, separate from the embedder ranking.

## Layout

- `src/mini_embed/tokenizer.py`: byte BPE
- `src/mini_embed/data.py`: dataset prep, chunking, and pairs
- `src/mini_embed/model.py`: encoder, sphere blocks, float and ternary linears
- `src/mini_embed/train.py`: contrastive training and checkpoints
- `src/mini_embed/eval.py`: Wikipedia, BEIR, BM25, latency, and sizes
- `src/mini_embed/infer.py`: CPU encode and search
- [REPORT.md](REPORT.md): research ranking and value score
- [PRODUCTION.md](PRODUCTION.md): production SKUs and pipeline (Phase 2)
- [RUNBOOK.md](RUNBOOK.md): prepare, train, eval, and search

## License

Wikipedia text is CC-BY-SA. Other Hugging Face sets keep their original licenses.
