# Report — Phase 1

Single-flag architecture grid on the selection harness. Phase map: [PHASES.md](PHASES.md). Pipeline glossary: [ARCHITECTURES.md](ARCHITECTURES.md).

**Harness:** `data/`, 100k Wikipedia sample, 924,604 pairs, **`max_len` 128**, seed 42. Grid: **2 epochs**, **AdamW** `wd=0.01`, val checkpoint **0.4× title + 0.6× rare**. Scores from `artifacts/<name>-eval.json` (CPU encode). Single seed—not a significance study.

**Accuracy** ranks models: `(2×SciFact + 2×NFCorpus + title R@10 + rare R@10) / 6` ([`metrics.py`](src/mini_embed/metrics.py)). Encode ms and ship bytes are **not** in the rank.

```bash
uv run python scripts/accuracy_from_eval.py --same-harness-only artifacts/*-eval.json
```

Ignore `smoke-*`, `dryrun-*`, `prod-*`, `phase1_1/`, and stray `rope --rope` when ranking this grid.

**Default encoder (`float`):** attention mixer, learned positions, mean pool, GELU FFN, sphere blocks, shared tower, 4 layers × 256-dim (~21.2M ship). Accuracy **0.430**, cross-topic **0.239**. In each pipeline section below, **`float` is listed first**; every other row is the same config with **one knob changed**—judge options against that default unless noted.

---

## Pipeline map

```text
tokens → [conv stem] → (mixer → FFN)×layers×loops → pool → normalize → search
```

Phase 1 changes **one** knob per run. Sections below follow this path.

---

## Overall ranking (all single-flag runs)

Dense encoders on `data/` @128, sorted by **accuracy**. **BM25: 0.590** (still above every trained row).

| rank | model | accuracy | cross-topic | title R@10 | rare R@10 | SciFact | NFCorpus | encode p50 ms | ship |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | wide | 0.455 | 0.262 | 0.953 | 0.727 | 0.347 | 0.176 | 2.62 | 45.9M |
| 2 | convstem | 0.450 | 0.243 | 0.966 | 0.762 | 0.316 | 0.169 | 1.60 | 21.2M |
| 3 | pool-attn | 0.449 | 0.236 | 0.968 | 0.785 | 0.306 | 0.165 | 1.40 | 21.2M |
| 4 | swiglu | 0.442 | 0.243 | 0.949 | 0.731 | 0.326 | 0.161 | 1.67 | 21.2M |
| 5 | relpos | 0.441 | 0.237 | 0.958 | 0.739 | 0.311 | 0.163 | 1.59 | 21.2M |
| 6 | ffn-512 | 0.440 | 0.256 | 0.932 | 0.683 | 0.343 | 0.170 | 1.23 | 17.0M |
| 7 | conv | 0.438 | 0.251 | 0.936 | 0.689 | 0.335 | 0.167 | 1.74 | 18.1M |
| 8 | linear | 0.434 | 0.240 | 0.943 | 0.700 | 0.312 | 0.169 | 1.82 | 21.2M |
| 9 | conv-k5 | 0.433 | 0.247 | 0.936 | 0.677 | 0.337 | 0.156 | 1.60 | 18.1M |
| 10 | float-temp07 | 0.431 | 0.231 | 0.951 | 0.712 | 0.297 | 0.166 | 1.63 | 21.2M |
| 11 | heads-8 | 0.431 | 0.241 | 0.936 | 0.688 | 0.318 | 0.164 | 1.40 | 21.2M |
| 12 | no-ffn | 0.431 | 0.245 | 0.928 | 0.681 | 0.322 | 0.168 | 0.83 | 12.8M |
| 13 | shallow | 0.431 | 0.244 | 0.928 | 0.682 | 0.325 | 0.163 | 0.82 | 14.9M |
| 14 | loops2 | 0.430 | 0.237 | 0.938 | 0.694 | 0.311 | 0.164 | 2.52 | 21.2M |
| 15 | float | 0.430 | 0.239 | 0.935 | 0.691 | 0.313 | 0.165 | 1.70 | 21.2M |
| 16 | sparse | 0.427 | 0.237 | 0.929 | 0.687 | 0.313 | 0.161 | 1.67 | 21.2M |
| 17 | float-bs256 | 0.421 | 0.230 | 0.928 | 0.675 | 0.311 | 0.149 | 1.38 | 21.2M |
| 18 | matryoshka | 0.418 | 0.224 | 0.931 | 0.682 | 0.296 | 0.152 | 1.44 | 21.2M |
| 19 | pool-max | 0.418 | 0.199 | 0.937 | 0.774 | 0.266 | 0.133 | 1.66 | 21.2M |
| 20 | asymmetric | 0.404 | 0.207 | 0.921 | 0.674 | 0.275 | 0.140 | 1.46 | 42.3M |
| 21 | alibi | 0.399 | 0.227 | 0.869 | 0.618 | 0.299 | 0.155 | 1.42 | 21.1M |
| 22 | float-no-rare | 0.399 | 0.229 | 0.907 | 0.571 | 0.303 | 0.154 | 1.35 | 21.2M |
| 23 | hash | 0.393 | 0.230 | 0.844 | 0.590 | 0.317 | 0.144 | 0.19 | 8.5M |
| 24 | narrow | 0.382 | 0.207 | 0.867 | 0.592 | 0.277 | 0.138 | 1.18 | 9.6M |
| 25 | float-nosphere | 0.375 | 0.169 | 0.908 | 0.664 | 0.214 | 0.125 | 1.36 | 21.2M |
| 26 | float-queue | 0.308 | 0.158 | 0.772 | 0.445 | 0.206 | 0.110 | 1.37 | 21.2M |
| 27 | rope | 0.293 | 0.185 | 0.637 | 0.385 | 0.259 | 0.110 | 1.60 | 21.1M |
| — | pool-first-last | 0.030 | 0.014 | 0.075 | 0.047 | 0.009 | 0.019 | 1.40 | 21.2M |
| — | pool-cls | 0.005 | 0.006 | 0.002 | 0.000 | 0.000 | 0.013 | 1.53 | 21.2M |
| — | BM25 | 0.590 | 0.397 | 0.993 | 0.961 | 0.522 | 0.271 | — | — |

Gaps under ~0.01 may be noise ([bottlenecks](#bottlenecks)).

---

## Baselines

**Dense default:** **`float`** (see intro)—reference for all architectural sections. **Lexical ceiling:** BM25 (not an encoder swap).

| system | accuracy | cross-topic | notes |
| --- | ---: | ---: | --- |
| **float** (default encoder) | 0.430 | 0.239 | Base config every section compares to. |
| BM25 | 0.590 | 0.397 | Lexical retrieval; beats all dense rows on every scored slice. |

---

## Core encoder (sphere vs ordinary residuals)

**Default:** **`float`** (hyperbolic/sphere residual blocks). Compare **`float-nosphere`** only against this row.

| model | accuracy | cross-topic | Δ acc vs float | takeaway |
| --- | ---: | ---: | ---: | --- |
| **float** (default) | 0.430 | 0.239 | — | Sphere blocks + shared query/doc tower. |
| float-nosphere | 0.375 | 0.169 | −0.055 | Ordinary residuals hurt BEIR most; sphere constraint load-bearing. |

---

## Token mixer (how words interact)

**Default:** **`float`** — global **attention** mixer. Other rows swap mixer only; ship ~21M unless noted.

| model | accuracy | cross-topic | SciFact | NFCorpus | takeaway |
| --- | ---: | ---: | ---: | ---: | --- |
| **float** (attention) | 0.430 | 0.239 | 0.313 | 0.165 | Default global attention—check alternatives against this. |
| conv | 0.438 | 0.251 | 0.335 | 0.167 | Local conv mixer beats float on accuracy; good BEIR/near 21M. |
| conv-k5 | 0.433 | 0.247 | 0.337 | 0.156 | Wider conv window; mixed vs conv-3. |
| linear | 0.434 | 0.240 | 0.312 | 0.169 | Cheaper mix; near float, slight cross-topic gain. |
| hash | 0.393 | 0.230 | 0.317 | 0.144 | No depth; fast/ tiny ship but Wikipedia scores suffer. |

---

## Position in the sequence

**Default:** **`float`** — **learned absolute** position embeddings. Position variants are judged vs this row.

| model | accuracy | cross-topic | takeaway |
| --- | ---: | ---: | --- |
| **float** (learned absolute) | 0.430 | 0.239 | Default position table—baseline for relpos / alibi / rope. |
| relpos | 0.441 | 0.237 | Best position swap; strong Wikipedia slices. |
| alibi | 0.399 | 0.227 | Fixed distance bias; below float. |
| rope | 0.293 | 0.185 | Failed on this harness—do not stack. |

---

## Local stem (pre-mix blur)

**Default:** **`float`** — no conv stem (tokens go straight into blocks). **`convstem`** adds the only alternative here.

| model | accuracy | cross-topic | rare R@10 | takeaway |
| --- | ---: | ---: | ---: | --- |
| **float** (no stem) | 0.430 | 0.239 | 0.691 | Default path—compare convstem against this. |
| convstem | 0.450 | 0.243 | 0.762 | +0.020 vs float; best ~21M accuracy among single-flag encoders. |

---

## Depth, width, and block shape

**Default:** **`float`** — **4 layers, 256-dim**, 4 heads, `ffn_dim` 1024, one block loop. Depth/width/head/FFN-width sweeps compare to this shape.

| model | accuracy | cross-topic | ship | takeaway |
| --- | ---: | ---: | ---: | --- |
| **float** (4×256, default) | 0.430 | 0.239 | 21.2M | Default depth and width—check wide/shallow/narrow/etc. against this. |
| wide | 0.455 | 0.262 | 45.9M | Accuracy leader; best cross-topic; cost is size and encode. |
| loops2 | 0.430 | 0.237 | 21.2M | Double pass shared weights ≈ float. |
| shallow | 0.431 | 0.244 | 14.9M | 2 layers; matches float with smaller ship / faster encode. |
| heads-8 | 0.431 | 0.241 | 21.2M | More heads, marginal vs float. |
| ffn-512 | 0.440 | 0.256 | 17.0M | Smaller MLP per block; **best cross-topic among non-wide** in grid. |
| narrow | 0.382 | 0.207 | 9.6M | 128-dim too small for this task. |

---

## Pooling (one vector per chunk)

**Default:** **`float`** — **mean** pool over token states. Pooling alternatives use the same encoder trunk.

| model | accuracy | cross-topic | rare R@10 | takeaway |
| --- | ---: | ---: | ---: | --- |
| **float** (mean pool) | 0.430 | 0.239 | 0.691 | Default aggregation—judge pool-attn / max / cls / first-last vs this. |
| pool-attn | 0.449 | 0.236 | 0.785 | #3 overall; highest rare R@10 in grid. |
| pool-max | 0.418 | 0.199 | 0.774 | High rare, weak BEIR. |
| pool-cls | 0.005 | 0.006 | 0.000 | Broken—do not use. |
| pool-first-last | 0.030 | 0.014 | 0.047 | Broken—do not use. |

---

## Feed-forward inside each block

**Default:** **`float`** — GELU MLP, `ffn_dim` **1024**. FFN swaps keep the same mixer, pool, and depth.

| model | accuracy | cross-topic | ship | takeaway |
| --- | ---: | ---: | ---: | --- |
| **float** (GELU MLP 1024) | 0.430 | 0.239 | 21.2M | Default FFN—compare swiglu and no-ffn to this. |
| swiglu | 0.442 | 0.243 | 21.2M | Strong swap; good BEIR components. |
| no-ffn | 0.431 | 0.245 | 12.8M | Attention-only viable; smaller ship. |

---

## Query vs document towers

**Default:** **`float`** — **one shared encoder** for query and document. **`asymmetric`** is the only alternative.

| model | accuracy | cross-topic | ship | takeaway |
| --- | ---: | ---: | ---: | --- |
| **float** (shared tower) | 0.430 | 0.239 | 21.2M | Default—check asymmetric against this. |
| asymmetric | 0.404 | 0.207 | 42.3M | Two towers; not worth 2× ship here. |

---

## Sparse and multi-resolution vectors

**Default:** **`float`** — single dense 256-d vector, no sparse head. **`sparse`** / **`matryoshka`** add structure on top of the same trunk recipe unless noted.

| model | accuracy | cross-topic | takeaway |
| --- | ---: | ---: | --- |
| **float** (dense only) | 0.430 | 0.239 | Default embedding—compare sparse dense row and matryoshka to this. |
| sparse (dense row only) | 0.427 | 0.237 | Mid-table; hybrid retrieval needs a separate weight sweep (`sparse_weight_sweep.py`). |
| matryoshka | 0.418 | 0.224 | Prefix dims trainable; small accuracy hit vs float. |

---

## Training recipe (same architecture as float)

**Default:** **`float`** — grid recipe (2 ep, AdamW, τ=0.05, batch 128, InfoNCE + title/rare val mix). Recipe-only runs must be read against this row.

| model | accuracy | cross-topic | takeaway |
| --- | ---: | ---: | --- |
| **float** (default recipe) | 0.430 | 0.239 | Base training setup—all recipe variants compare here. |
| float-temp07 | 0.431 | 0.231 | Temperature 0.07 ≈ float. |
| float-bs256 | 0.421 | 0.230 | Large batch slightly hurts. |
| float-no-rare | 0.399 | 0.229 | Rare R@10 0.571—rare pairs matter (−0.12 rare vs float). |
| float-queue | 0.308 | 0.158 | Queue negatives hurt badly. |

---

## Conclusion

**Leaders (~21M ship):** **convstem** 0.450, **pool-attn** 0.449, **relpos** 0.441; **wide** 0.455 if size is acceptable. **Mixer/FFN singles:** conv 0.438, linear 0.434, swiglu 0.442, no-ffn 0.431. **Reject:** rope, pool-cls, pool-first-last, float-queue. **BM25** 0.590 still beats every dense row on this composite.

Follow-on work (combinations, ship lock, scale) is tracked in [PHASES.md](PHASES.md)—not in this report.

---

## Bottlenecks

**Accuracy.** BM25 leads all slices. float rare R@10 0.691; weak when rare token is not in first chunk (see eval JSON slices). float SciFact/NFCorpus 0.313 / 0.165 vs BM25 0.522 / 0.271.

**Data.** ~925k pairs; val checkpoint on 512 title+rare queries, not BEIR.

**Context.** 128-token truncation for train and eval.

**Search.** ~82 ms p50 exact cosine on ~67k chunks; encode ~1.5–2.6 ms not the bottleneck on this harness.

**Measurement.** One seed; treat &lt;0.01 accuracy gaps as tentative.

---

## Sources

- Grid evals: `artifacts/<name>-eval.json` per [`scripts/phase1_grid_entries.sh`](scripts/phase1_grid_entries.sh)
- Rank: `uv run python scripts/accuracy_from_eval.py --same-harness-only artifacts/*-eval.json`
- BM25 BEIR cache: `data/bm25_beir_scifact.json`, `data/bm25_beir_nfcorpus.json`