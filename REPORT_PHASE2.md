# Report — Phase 2 (partial)

This report covers the first big Phase 2 experiment: does an extra “learn from raw text first” step help our best model from Phase 1.1, or is the old recipe still better?

The model we care about is **conv-w-sw**—the winner from Phase 1.1. Phase 2 is not trying new architectures; it is trying better **training** and, later, better **serving** (smaller downloads, faster search).

More detail on the plan lives in [ROADMAP.md](ROADMAP.md). The technical JEPA design is in [JEPA.md](JEPA.md). Phase 1 and 1.1 background is in [REPORT_PHASE1.md](REPORT_PHASE1.md).

---

## How we decide if a model is “good”

Every model is judged on the **same fixed test battery** so scores are comparable.

We mix four kinds of questions:

1. **Wikipedia — find by article title** (in-domain: the model saw this style of text while training).
2. **Wikipedia — find by a rare word** (harder: the word may only appear deep in the article).
3. **SciFact** (scientific claims; the model did not train on this dataset).
4. **NFCorpus** (nutrition / health passages; also outside training).

We roll those into one **accuracy** number (BEIR sets count twice in the blend so “works on unfamiliar topics” matters). **Cross-topic** is the average of the two outside datasets only.

We also show **BM25**—classic keyword search—as a reminder that “neural” is not automatically “better.” BM25 still beats every model we have trained.

**Important limitations**

- Each model is trained once with a fixed random seed. Small score differences (around one point on a 0–1 scale) might be luck.
- Training only sees **128 characters/tokens of context** per chunk. Longer articles are cut into pieces; that caps how much the model can “see” at once.
- While training, we save the “best” checkpoint using a **small Wikipedia validation set** (title + rare-word queries). That choice does **not** always match SciFact or NFCorpus. A model can look great during training and still slip on the outside benchmarks.

**Compare scores yourself**

```bash
uv run python scripts/accuracy_from_eval.py --same-harness-only \
  artifacts/phase1_1/conv-w-sw-eval.json \
  artifacts/phase2/conv-w-sw/jepa-ft-eval.json
```

---

## What we ran: three experiment types (E1, E2, E3)

Three recipes on the **same** network shape:

| Label | What runs | Status |
| --- | --- | --- |
| **E1** | Train only on “query ↔ correct passage” pairs, from random weights. This is the Phase 1.1 winner. | Done |
| **E2** | **Monolithic:** one full JEPA pass on all train chunks, then one full pair-training run (same recipe as E1). Not alternating batches—see [§ Alternating pretrain / contrastive batches](#alternating-pretrain--contrastive-batches). | Done |
| **E3** | Stop after the unlabeled practice. **Do not** run pair training. Test whether that alone is already good enough to search. | Not run yet |

### Why E3 exists

E2 mingles two stories: “Did unlabeled practice help?” and “Did pair training finish the job without breaking anything?” E3 answers only the first question. If E3 is weak, the extra pretraining step did not learn search-ready representations by itself. If E3 is decent but E2 is worse than E1 (what we saw), pair training—or **how** we ran it—may be overwriting useful weights. If E3 somehow beat E1, we would rethink whether pair training is even necessary.

Run E3 (CPU, ~15–20 minutes):

```bash
./scripts/eval_phase2_jepa_e3.sh
```

---

## Results: E2 (pretrain + pair training) vs E1 (pair training only)

### Summary

| Model | Overall accuracy | Outside topics (cross-topic) | Wikipedia title | Wikipedia rare word | SciFact | NFCorpus | Time to encode one batch (median) | Download size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1 (baseline)** | **0.469** | **0.253** | **0.977** | **0.826** | **0.337** | **0.169** | 2.80 ms | 35.7 MB |
| E2 (JEPA then same training) | 0.459 | 0.239 | 0.975 | 0.822 | 0.311 | 0.167 | 2.77 ms | 35.7 MB |
| Keyword baseline (BM25) | 0.590 | 0.397 | 0.993 | 0.961 | 0.522 | 0.271 | — | — |

**E2 lost about one point** on overall accuracy versus E1. Speed and file size are essentially the same—the extra training did not buy a cheaper or faster model.

### Where E2 lost ground

- **SciFact** took the biggest hit (roughly **−0.026** on the ranking metric we use for that set). That is “find the right scientific abstract,” which is exactly the kind of task we care about for generalization.
- **NFCorpus** barely moved.
- **Wikipedia** title and rare-word scores dipped slightly—not a collapse, but no compensating win on in-domain search.

During E2’s pair-training phase, the **internal** validation scores looked as good as or better than E1 at the same point in training. The **full** test battery did not agree. Saving checkpoints based only on Wikipedia validation is a recurring blind spot (see Phase 1 report bottlenecks).

### Run notes

- Unlabeled pretraining was accidentally run **twice** (~2¼ hours each); only the second run’s weights were kept.
- Fine-tune ran once to completion; the checkpoint we evaluated was the best on Wikipedia validation partway through, not necessarily the last step.
- E2 is **not** a reason to throw away the idea of pretraining forever—it is a reason this **specific** recipe (settings, length, and order of steps) did not beat the simpler path.

### Bottom line for E2

Do **not** treat JEPA + full pair training as the default for Phase 2 lock-in. Run **E3** next. If you revisit JEPA, change the recipe (see improvements below) rather than repeating the same run.

---

## What is still open in Phase 2

| Track | Meaning | Status |
| --- | --- | --- |
| **2a** | Tweaking learning rate, temperature, etc., on the cheap dataset | Not started |
| **2b** | Retrain on ~2M pairs once settings are chosen | Waiting on a winner |
| **2c** | Compress weights for smaller downloads | Not started |
| **2d** | Faster search, smaller indexes, optional keyword+dense mix | Not started |

---

## Potential improvements (thorough)

Directions for **both** the baseline (E1 / conv-w-sw) and the JEPA path (E2+). Grouped by goal. Each item needs a run and the same **test** harness ([PHASES.md](PHASES.md)); **training** data size is a separate knob.

### Training data scale (read this first)

| Stage | Training pairs (approx.) | Chunk length | Role |
| --- | ---: | ---: | --- |
| **Screening** (where E1/E2 ran) | ~0.9M (`data/`) | 128 | Cheap comparisons: architecture choices, JEPA yes/no, LR/temperature (2a). |
| **Confirmation** (**next serious trains**, Phase **2b**) | ~2M (`data/phase2/` planned) | 128 | Same **eval** as Phase 1.1; more Wikipedia, GooAQ, StackExchange, NLI, Quora in the **train** mix ([ROADMAP.md](ROADMAP.md#2b-confirm-on-2m-pairs)). Roughly **2×** wall-clock per run vs screening. |
| **Scale** (after lock) | ~4–5M | 256 | New harness—compare only to other scale runs ([SCALE.md](SCALE.md)). |

E1 at **0.469** and E2 at **0.459** are **screening** scores from **monolithic** JEPA then contrastive (E2). Improvements below say whether they belong on **~0.9M**, on the **~2M** confirm pass, or on **scale**—including [alternating pretrain/refine batches](#alternating-pretrain--contrastive-batches) sharded across 2b sources—not only single-phase trains.

**2b constraints that shape suggestions:** reuse tokenizer and held-out test files from `data/`; Wikipedia train expansion must not leak into existing test articles; compare 2b eval to Phase 1.1 numbers **without** `--same-harness-only` if the data directory differs (train manifest changes; test harness unchanged).

---

### A. More accurate results — baseline model (E1, pair training only)

**1. Pick checkpoints with outside tests in mind**

Today the saved “best” model is chosen from ~512 Wikipedia validation queries (title + rare word). SciFact and NFCorpus are invisible during that choice. E2 looked strong on that validation while weak on SciFact after full eval.

*Improvement:* Blend Wikipedia val with a small fixed BEIR sample when saving checkpoints. *When:* **Implement before 2b**—confirmation runs are too expensive to discover the same mismatch at the end. Optional lightweight version on 2a screening. *Trade-off:* Slower training loops; less surprise on outside topics.

**2. Learning rate and temperature (Phase 2a on ~0.9M)**

The baseline uses learning rate `3e-4`, two epochs over pairs, temperature `0.05`. Wide models often need a narrower learning-rate window.

*Improvement:* Try `1e-4` and `6e-4`, then temperature `0.03` with the better LR ([ROADMAP.md](ROADMAP.md#2a-screen-training-settings-on-data)). *When:* **Screen on `data/` only**—roadmap explicitly avoids longer training here because **2b already adds steps** via more pairs. Carry the winning LR/temp into 2b; do not re-sweep the whole grid on ~2M unless screening was inconclusive. *Trade-off:* `6e-4` can diverge (linear-w-sw precedent).

**3. Richer training pairs (Phase 2b — primary accuracy lever)**

~925k pairs screens ideas; a 6-layer model likely has headroom that only shows up with more diverse supervision (Q&A, NLI, forums, more Wikipedia articles).

*Improvement:* Build `data/phase2/` (~2M pairs, 128 tokens), train **conv-w-sw** once with the 2a-locked recipe—init from E1 `best` or scratch per roadmap convention. *When:* **After** E3 + 2a; this is the **next training run** that should matter for absolute accuracy vs **0.469**. Re-eval with the same SciFact/NFCorpus/Wikipedia **tests**. If val is still climbing at end of 2 epochs, try **one extra epoch on the leader only** ([ROADMAP.md](ROADMAP.md#2b-confirm-on-2m-pairs)). *Trade-off:* Data prep (`PAIR_CAPS` / prepare changes); ~1.5–3 h GPU per full train.

**4. Harder negatives during pair training**

The model learns by contrasting the true passage with others in the batch. Easy negatives encourage shallow shortcuts; with **more** pairs at 2b, in-batch negatives are more diverse but not necessarily **hard**.

*Improvement:* Mine or queue confusing wrong passages. *When:* **2b or after**, on the locked recipe only—needs new code ([ROADMAP.md](ROADMAP.md#2b-confirm-on-2m-pairs) optional list). Poor fit for tiny screening runs (noisy, unstable). At ~2M pairs the same trick may pay off more than on 0.9M because the model has already learned coarse structure. *Trade-off:* Engineering and tuning time.

**5. Longer context (Scale, not 2b)**

Chunks are 128 tokens through Phase 2 confirmation. Rare words and citations often sit later in an article.

*Improvement:* **~4–5M pairs at 256 tokens** with train/eval/index aligned ([SCALE.md](SCALE.md)). *When:* **After** Phase 2 lock—not the upcoming ~2M @128 pass. *Trade-off:* New harness; slower encode and larger indexes.

**6. BM25 hybrid**

BM25 still leads the scoreboard. Dense models win some semantic matches; keywords win exact terms.

*Improvement:* Sparse head + blend, or score fusion (Phase 2d). *When:* **After** float leader is clear on 2b—retrain with `--sparse` if pursued; index/sweep work does not need the bigger pair set. At larger corpus scale, hybrid matters more because dense-only recall on tail terms stays weak. *Trade-off:* Index size (~2 GB in earlier sparse experiments).

---

### B. More accurate results — JEPA path (E2, E3, and future pretraining)

**1. Run E3 before more GPU on JEPA or 2b**

CPU eval on `jepa/best` without pair training. Separates “did unlabeled practice help?” from “did fine-tune help or hurt?”

*Improvement:* `./scripts/eval_phase2_jepa_e3.sh`. *When:* **Before** any revised JEPA train or before spending 2b budget on a JEPA recipe. *Trade-off:* ~15–20 minutes.

**2. Gentler pair training after pretrain**

E2 used the **same** pair recipe as scratch (2 epochs, `3e-4`), which may erase BEIR-friendly behavior.

*Improvement:* Shorter fine-tune, lower LR, or partial layer freeze after pretrain. *When:* **Screen on `data/`** if E3 shows a decent encoder; if a variant beats E1, **then** take that pretrain+FT recipe to **2b**—do not run full ~2M JEPA+FT until screening wins. At 2b, total pair steps **roughly double** anyway; a gentler FT may need **even fewer** epochs than on 0.9M. *Trade-off:* Small grid on screening data.

**3. Tune the unlabeled stage (E4/E5 in [JEPA.md](JEPA.md))**

VICReg, 25% mask, cosine loss were starting points.

*Improvement:* Anti-collapse and masking ablations. *When:* **Screening only**, and only if E3 is promising—each pretrain is ~2+ h on current chunk count. At **2b**, `train_chunks.jsonl` grows with Wikipedia train split and caps in prepare—pretrain sees **more unlabeled text** for the same architecture; a recipe that barely helps at 0.9M may deserve **one** replay on the larger chunk corpus before abandoning JEPA. *Trade-off:* Multiplied GPU if chased on both sizes.

**4. Version pretrain outputs**

Duplicate pretrain on screening data wasted ~2 h and overwrote weights.

*Improvement:* Separate OUT dirs or script guards. *When:* **Always**—especially before **2b** pretrain, which will be longer and should not be clobbered. *Trade-off:* Disk.

**5. JEPA on the ~2M confirm pass (only if screening justifies it)**

E2 at 0.459 does **not** earn a default 2b JEPA run.

*Improvement:* If E3 or a revised E2 beats E1 on `data/`, run pretrain on **`data/phase2/` train chunks** (same tokenizer, no test leakage), then contrastive train on ~2M pairs with the 2a-locked hyperparameters. *When:* **2b**, conditional on screening. Otherwise put the full 2b GPU budget into **E1-style** conv-w-sw only—the most likely path to beat **0.469** on the unchanged harness. *Trade-off:* Pretrain + FT wall-clock on top of an already ~2× longer pair train.

---

### Alternating pretrain / contrastive batches

This is the training shape we discussed alongside E2: **not** “all JEPA, then all contrastive,” but **repeated rounds** of (1) meaning learning on a **slice** of unlabeled chunks and (2) **contrastive refinement** on pairs—then the next slice of text, then refine again.

```text
JEPA (chunk batch A)  →  contrastive refine  →  JEPA (batch B, new text)  →  refine  →  …
   broader span geometry      query–passage           more coverage           sharpen search
```

**What each phase is doing**

- **JEPA (pretrain)** updates the same encoder on **unlabeled** windows: masked span prediction + anti-collapse. The goal is stable, non-degenerate representations of text—not labels. It is “general” only in the sense that it does not use query–passage pairs; it still optimizes a **specific** objective on Wikipedia-style chunks.
- **Contrastive refinement (fine-tune)** pulls those representations into **search geometry**: matching queries to the right passage and pushing away other passages in the batch. That step is what **spreads and separates** “knowledge points” in the vector space so cosine distance matches retrieval.

**Why alternate instead of one block of each (what E2 did)**

E2 ran ~37k JEPA steps on the **entire** `train_chunks.jsonl`, then ~29k contrastive steps on **all** pairs—two monolithic phases. That is simple but:

- A long contrastive phase may **overwrite** BEIR-friendly directions before you add more unlabeled text (E2’s SciFact drop vs strong Wikipedia val fits this story).
- A long second JEPA phase at full learning rate can **move** the encoder away from a good retrieval fit—it is not a separate memory; both objectives share one weight tensor.

Alternating with **smaller data batches** is a bet that you can **widen the representation base** (more text over time) while **re-tightening retrieval** after each widening step, instead of committing to one huge refine at the end. Use short refine rounds and moderate JEPA rounds between them to limit interference; validate with E3 and a short pilot on `data/` before 2b.

**Fit with the bigger ~2M training run (2b)**

Screening (~0.9M pairs, ~1.2M chunks) is small enough that monolithic E2 is a fair A/B. **Confirmation (~2M pairs)** is where batched curriculum is more compelling:

- **Shard by source or article hash:** e.g. pretrain on Wikipedia train chunks only → contrastive on Wikipedia pairs → pretrain on GooAQ/StackExchange chunk text (if present in prepare) → contrastive on those pair subsets—see [ROADMAP.md](ROADMAP.md#2b-confirm-on-2m-pairs) mix.
- **Shorter epochs per round:** each JEPA round might be a fraction of an epoch over one shard; each refine round might be **less than two full epochs** on the matching pair shard, with **lower LR** after the first refine so later JEPA steps do not erase BEIR.
- **Same test harness:** held-out Wikipedia + SciFact + NFCorpus stay fixed; only **train** manifests grow. Compare final checkpoint to E1 **0.469** the same way as a single 2b train.

At **scale** (~4–5M @256), the same pattern applies with larger shards—still not implemented as one command.

**What the repo supports today**

There is **no** single “alternating trainer.” You chain CLIs and **separate output dirs** per round (so runs are not clobbered):

| Step | Typical command |
| --- | --- |
| JEPA on shard | `pretrain --data … --out artifacts/…/jepa-round1` (optional `--init` previous `best` for round 2+) |
| Refine on pair shard | `train --init …/jepa-round1/best --data … --out …/ft-round1` (may need pair filtering or a data dir per shard when implemented) |
| Next JEPA | `pretrain --init …/ft-round1/best --out …/jepa-round2` on **different** `train_chunks` subset |
| Next refine | `train --init …/jepa-round2/best …` |

Chunk subsets today mean **filtering** `train_chunks.jsonl` / pair JSONL or using staged `data/` trees—automation is future work.

**When to try it**

| Stage | Recommendation |
| --- | --- |
| **Screening (`data/`)** | After **E3**. One **pilot** (2 rounds, shortened steps) only if E3 shows the JEPA encoder is not useless—do not spend 2b GPU on curriculum before that. |
| **2b (~2M)** | Main candidate if pilot beats monolithic E2 or E3≈E1; pair naturally with sharded sources from `data/phase2/`. |
| **If E3 is weak** | Prefer **E1-only 2b**; alternating JEPA is unlikely to pay off. |

E2 at **0.459** does **not** validate monolithic JEPA+FT; it also does **not** disprove alternating batches—that schedule was not run.

---

### C. Training efficiency (less wall-clock, less VRAM)

**1. One job at a time on the GPU**

A second fine-tune process OOM’d and risked corrupting checkpoints.

*Improvement:* Check `pgrep` / `nvidia-smi` before long jobs. *When:* Critical for **2b** runs (longer, more to lose). *Trade-off:* None.

**2. Pretrain batch 32 vs fine-tune batch 64**

JEPA holds student, EMA teacher, and predictor—batch 32 on 8 GB VRAM; pair training stays at 64.

*Improvement:* Gradient accumulation for pretrain. *When:* Worth trying on **screening** pretrain; at **2b** more chunks mean **more pretrain steps per epoch**—stability matters more, wall-clock grows. *Trade-off:* Slower steps per effective batch.

**3. Allocate GPU to the right stage**

Screening (~0.9M): cheap reject/accept (E3, 2a, fixed JEPA recipe). Confirmation (~2M): **few** full trains on the locked winner. Scale (~4–5M @256): one stack only.

*Improvement:* If E3 is weak, **skip further JEPA** and send the next **training** run to **E1 conv-w-sw on ~2M pairs** with screened LR/temp—not another 0.9M experiment. *Trade-off:* May leave JEPA upside unexplored unless E3 says otherwise.

**4. Do not double pretrain before 2b**

*Improvement:* Chain scripts (`train_phase2_jepa.sh`) and `PRETRAIN_ONLY=1` for E3; separate artifact dirs per run. *When:* Before any **2b** pretrain replay. *Trade-off:* Disk.

**5. Screening vs confirmation epoch policy**

Roadmap: **2 epochs** on `data/` for 2a; on 2b, **2 epochs** first, optional **third epoch only if val still climbing**.

*Improvement:* Avoid tuning epoch count on 0.9M then blindly copying to 2M—use screening for LR/temp, use 2b val curve for epoch decision. *Trade-off:* One extra 2b train if the curve justifies it (~hours).

---

### D. Speed and size at serving time (both models, mostly Phase 2d)

Apply to whichever **float** recipe wins **2b** (or scale). Bigger **training** sets do not change ship size; they may change whether compression is acceptable.

**1. Weight compression (ternary)**

Quantized weights shrink the download. Phase 2c compares accuracy vs size on the float parent.

*Improvement:* Ternary on the **2b (or scale) float leader**, not on screening checkpoints meant to be thrown away. A model trained on more data may tolerate compression better—or need float if 2b gains are thin. *Trade-off:* Possible accuracy loss; kernel-dependent encode speed.

**2. Index storage format**

float32 vs int8 vs binary (+ rescore).

*Improvement:* Sweep on CPU **after** the 2b eval checkpoint—no retraining. Index size grows with **indexed** chunks (app corpus), not directly with training pairs. *Trade-off:* Binary speed vs recall.

**3. Encode vs search time**

On this harness, search ~80 ms median vs encode ~2–3 ms. Larger **training** data does not change these until you index more documents at serve time.

*Improvement:* ANN when brute-force search outgrows the VM—becomes more important at **scale** deployment with big indexes. *Trade-off:* Complexity.

**4. Hybrid sparse + dense**

*Improvement:* Retrain **2b leader** with `--sparse` if hybrid is in scope; sweep weights (Phase 2d). More training text does not remove the need for lexical signal vs BM25. *When:* After accuracy on ~2M is locked, before or in parallel with scale—not on every screening run. *Trade-off:* Large indexes.

---

## Corpora for JEPA-style pretrain

JEPA here needs **unlabeled contiguous text** chunked like search indices: title + body, **128 tokens**, overlap **32** ([`chunking.py`](src/mini_embed/chunking.py)). The model masks a **span** inside a window and predicts its embedding from the rest. That favors prose with local coherence—not single short sentences in isolation.

### What we use today

| Corpus | In JEPA (`train_chunks.jsonl`) | In contrastive pairs |
| --- | --- | --- |
| **Wikipedia** (train-split articles only) | **Yes** — sole source today | Yes (title / lead / rare) |
| GooAQ, NLI, MS MARCO, NQ, StackExchange, Quora | **No** | Yes (via [`data.py`](src/mini_embed/data.py) loaders) |

So E2 pretrain saw **encyclopedic English** only, while fine-tune also saw Q&A, NLI, forum, and web-search-style **pairs**. That mismatch is one reason to ask for **better JEPA corpora**, especially before **2b**, when pair volume grows but chunks stay Wikipedia-only unless we extend `prepare`.

### What makes a dataset a good JEPA fit

| Property | Why it matters |
| --- | --- |
| **Passage-length text** | Span masking needs enough tokens; one-line pairs (Quora, NLI anchors) are poor windows. |
| **Local semantics** | Predicting a hidden span assumes the surrounding tokens actually determine it (articles, answers, posts—not random tag lists). |
| **Domain overlap with retrieval** | Pretrain on text **like what you will index** (Wikipedia chunks) helps in-domain rare/title; diverse passages help before contrastive maps queries to docs. |
| **No test leakage** | Same rule as Wikipedia: article- or document-level split so eval harnesses stay clean. |
| **License / HF pin** | Match existing `DATASETS` pinning in `data.py`. |

JEPA does **not** need labels. Passage text can be taken from fields that are already used as **positives** in pair loaders (answers, selected MS MARCO passages, post bodies) without using the query side during pretrain.

### Sources already in the repo (pair data → candidate chunk text)

Rough suitability for **future** `train_chunks` expansion (would need small `prepare` / backfill work—not implemented):

| Source | Text to chunk | JEPA fit | Retrieval angle |
| --- | --- | --- | --- |
| **Wikipedia** | Article windows | **Best** for current harness | Matches indexed eval chunks |
| **MS MARCO** | Selected `passage_text` (ignore query at JEPA time) | **Strong** — web passages, paragraph scale | Close to classic passage retrieval |
| **GooAQ** | `answer` strings | **Good** — explanatory prose | Aligns with open-domain Q&A pairs in train |
| **Natural Questions** | `answer` passages | **Mixed** — often short; skip or filter by length | Same domain as NQ pairs |
| **StackExchange** | `post` fields from post–post pairs (not title-only rows) | **Good** — technical explanations | Forum tone unlike Wikipedia; helps breadth |
| **NLI** | `positive` (or concat anchor+positive) | **Weak** for span JEPA — mostly one–two sentences | Better left to contrastive only |
| **Quora** | Duplicate question text | **Weak** — short, redundant | Contrastive only |

For **alternating batches** on **2b**, a sensible order might be: Wikipedia chunks → refine on Wikipedia pairs → GooAQ/MS MARCO passage chunks → refine on those pair caps → repeat—so each JEPA round’s text domain matches the next contrastive shard ([§ Alternating batches](#alternating-pretrain--contrastive-batches)).

### Gaps vs our eval weaknesses

E2 lost most on **SciFact** (biomedical/scientific claims). Wikipedia JEPA does not emphasize that register.

| Need | Corpus ideas | In repo? |
| --- | --- | --- |
| Scientific / biomedical prose | PubMed abstracts, PLOS, S2ORC snippets, `sentence-transformers/paq` filtered—pinned HF sets | **Not wired**; would be new `DATASETS` entry + chunk export |
| Nutrition / consumer health | NFCorpus train docs are eval-only; similar text from general health sites is tricky (license); Wikipedia covers some | Partially via Wikipedia only |
| General web diversity | FineWeb, C4, RedPajama-sample | **Not wired**; large downloads; domain far from Wikipedia |

Adding **scientific abstracts** (even a capped slice) to `train_chunks` is the most direct experiment if SciFact stays flat after E1 **2b**—still evaluated on the **same** harness; only train text changes.

### What is probably *not* worth JEPA compute

- **BEIR eval corpora** as pretrain text (SciFact/NFCorpus **test** docs)—leakage risk and wrong role (those are for measurement).
- **Query strings only**—too short; no span structure.
- **Massive generic crawl** before fixing chunk policy alignment—train/serve mismatch if the app indexes Wikipedia-style notes, not random web snippets.

### Practical next steps (data, not code yet)

1. **E3 on current Wikipedia-only JEPA** — baseline for “is the encoder useful at all?”
2. **2b default (E1 path):** more **pairs** from existing sources; JEPA optional.
3. **If revisiting JEPA on 2b:** extend `train_chunks.jsonl` with **MS MARCO + GooAQ (+ maybe StackExchange) passage chunking** using the same `max_len`/overlap; keep Wikipedia train-split rules for wiki.
4. **If SciFact is still the bottleneck:** pilot one pinned **PubMed-abstract** (or similar) chunk stream, small cap, one alternating round—compare harness SciFact only after full eval.

Document any new corpus in manifest (`train_chunks` hash, source counts) so screening and 2b runs stay comparable.

---

## Sources

| Item | Path |
| --- | --- |
| E1 eval | `artifacts/phase1_1/conv-w-sw-eval.json` |
| E2 eval | `artifacts/phase2/conv-w-sw/jepa-ft-eval.json` |
| E3 eval (when run) | `artifacts/phase2/conv-w-sw/jepa-eval.json` |
| Pretrain log | `artifacts/phase2/conv-w-sw/jepa/pretrain.log` |
| Fine-tune log | `artifacts/phase2/conv-w-sw/jepa-ft/train.log` |
| Train scripts | `scripts/train_phase2_jepa.sh`, `scripts/train_phase2_jepa_ft.sh` |
| E3 eval script | `scripts/eval_phase2_jepa_e3.sh` |

Accuracy formula and phase definitions: [PHASES.md](PHASES.md).