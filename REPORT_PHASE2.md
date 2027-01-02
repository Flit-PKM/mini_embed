# Report — Phase 2 (partial)

This page is about one question: does an extra first step, where the model learns from plain text with no labels, help our best model from Phase 1.1?

**JEPA** is that first step. The model hides part of a text chunk and tries to guess the meaning of the hidden part from the rest.

**Screening so far:** E2 (JEPA then pair training) **0.459** vs E1 **0.469**. E3 (JEPA only) **0.006** — pretrain alone is not a retrieval model; pair training is required. No JEPA recipe has beaten E1 yet.

The model under test is **conv-w-sw**, the Phase 1.1 winner. Phase 2 keeps that design fixed. It changes **training**, and later **serving** (smaller downloads, faster search).

The plan is in [ROADMAP.md](ROADMAP.md). The JEPA design is in [JEPA.md](JEPA.md). Phase 1 and 1.1 results are in [REPORT_PHASE1.md](REPORT_PHASE1.md).

---

## How I decide if a model is good

Every model takes the **same fixed test**. That is the only fair way to compare scores.

The test mixes four kinds of questions:

1. **Wikipedia — find by article title.** The model saw this kind of text in training.
2. **Wikipedia — find by a rare word.** Harder: the word may sit deep in the article.
3. **SciFact.** Scientific claims. The model did not train on this set.
4. **NFCorpus.** Nutrition and health passages. Also outside training.

**nDCG** is a ranking score. It is higher when the right documents sit near the top of the list. SciFact and NFCorpus use nDCG@10 (top 10 results).

Those four scores become one **accuracy** number. The two outside sets count twice, so “works on unfamiliar topics” matters. **Cross-topic** is the average of those two outside scores only.

**BM25** is classic keyword search. It needs no neural model. It still beats every model I have trained. I keep it on the scoreboard so “neural” is not treated as automatically better.

**Checkpoint** means a saved copy of the model’s weights.

**Important limitations**

- Each model is trained once, with one fixed random start (seed 42). A gap of about one point on a 0–1 scale might be luck.
- Training only sees **128 tokens** of a chunk at a time. Longer articles are cut into pieces. That caps how much the model can see at once.
- During training I save the “best” checkpoint using a **small Wikipedia check set** (title and rare-word questions). That choice does **not** always match SciFact or NFCorpus. A model can look strong on that check and still slip on the outside tests.

**Compare scores yourself**

```bash
uv run python scripts/accuracy_from_eval.py --same-harness-only \
  artifacts/phase1_1/conv-w-sw-eval.json \
  artifacts/phase2/conv-w-sw/jepa-ft-eval.json \
  artifacts/phase2/conv-w-sw/jepa-eval.json
```

---

## What I ran: three recipes (E1, E2, E3)

All three use the **same** network shape.

| Label | What runs | Status |
| --- | --- | --- |
| **E1** | Train only on “question ↔ correct passage” pairs, starting from random weights. This is the Phase 1.1 winner. | Done |
| **E2** | One full JEPA pass on all train chunks, then one full pair-training run (same recipe as E1). Not alternating rounds. | Done |
| **E3** | Stop after the unlabeled practice. Skip pair training. Test whether that alone is already good enough to search. | Done — see [E3 results](#results-e3-jepa-pretrain-only) |

**Contrastive training** (pair training) shows the model a question and the passage that should match. It pulls those two fingerprints together and pushes other passages away.

### Why E3 exists

E2 mixes two stories: “Did unlabeled practice help?” and “Did pair training finish the job without breaking anything?” E3 answers only the first.

- **E3 result:** pretraining alone did **not** learn search-ready fingerprints (**0.006** accuracy).
- If E3 were decent but E2 trailed E1, pair training — or **how** it was run — would be the suspect. Observed: E3 is near zero; E2’s gap vs E1 is not “fine-tune ruined a good encoder.”
- If E3 beat E1, I would ask whether pair training is even needed.
- If E3 shows clear topic structure (same-subject notes lining up) but weaker search scores, JEPA is learning the right shape, and the hand-off to pair training is where it is lost. The topic checks below are how I see that.

E3 eval: `./scripts/eval_phase2_jepa_e3.sh` (CPU, ~15–20 minutes). Output: `artifacts/phase2/conv-w-sw/jepa-eval.json`.

---

## Results: E2 (pretrain + pair training) vs E1 (pair training only)

### Summary

| Model | Overall accuracy | Outside topics (cross-topic) | Wikipedia title | Wikipedia rare word | SciFact | NFCorpus | Time to encode one batch (median) | Download size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1 (baseline)** | **0.469** | **0.253** | **0.977** | **0.826** | **0.337** | **0.169** | 2.80 ms | 35.7 MB |
| E2 (JEPA then same training) | 0.459 | 0.239 | 0.975 | 0.822 | 0.311 | 0.167 | 2.77 ms | 35.7 MB |
| Keyword baseline (BM25) | 0.590 | 0.397 | 0.993 | 0.961 | 0.522 | 0.271 | — | — |

E2 scored **0.459**. E1 scored **0.469**. That is about one point on overall accuracy. Speed and file size are essentially the same. The extra training did not make a cheaper or faster model.

This JEPA recipe **has not beaten the baseline** (E2 **0.459**). E3 shows the pretrain stage alone does not deliver search. Further JEPA work is optional screening only unless a revised recipe beats E1; the default path to 2b is E1-style training on more pairs.

### Where E2 lost ground

- **SciFact** took the biggest hit (about **−0.026** on nDCG@10). That is “find the right scientific abstract,” which is the kind of outside-topic task I care about.
- **NFCorpus** barely moved.
- **Wikipedia** title and rare-word scores dipped a little. Not a collapse, and no win on in-domain search to make up for SciFact.

During E2’s pair-training phase, the **internal** Wikipedia check scores looked as good as or better than E1 at the same point. The **full** test did not agree. Saving checkpoints from Wikipedia checks alone is a known blind spot (see the Phase 1 report).

### Run notes

- Unlabeled pretraining was accidentally run **twice** (~2¼ hours each). Only the second run’s weights were kept.
- Pair training after JEPA ran once to the end. The checkpoint I tested was the best on the Wikipedia check partway through, not necessarily the last step.
- E2 is **not** a reason to throw away pretraining. It is a reason this **specific** recipe (settings, length, and order of steps) has not beaten the simpler path yet.

### What E2 means for the next step

E2 still trails E1. Pair training after JEPA is **required** for search—see E3 below—not optional polish.

---

## Results: E3 (JEPA pretrain only)

Checkpoint: `artifacts/phase2/conv-w-sw/jepa/best` (`stage`: `jepa-pretrain`, saved at pretrain step **4500** on Wikipedia val ≈ **0.004**—the same useless signal as during pretrain logs). Full harness eval, CPU encode, same test as E1/E2.

### Summary (ranked with E1 and E2)

| Model | Overall accuracy | Cross-topic | Wikipedia title | Wikipedia rare | SciFact nDCG@10 | NFCorpus nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **E1 (baseline)** | **0.469** | **0.253** | **0.977** | **0.826** | **0.337** | **0.169** |
| E2 (JEPA → pair train) | 0.459 | 0.239 | 0.975 | 0.822 | 0.311 | 0.167 |
| **E3 (JEPA only)** | **0.006** | **0.008** | **0.002** | **0.002** | **0.000** | **0.015** |

E3 is **not** marginally weak—it is **broken for retrieval** on this harness. Wikipedia title recall@10 ≈ **0.002** (random-level on ~5k queries). SciFact nDCG@10 is **0.000** (recall@10 **0** on 300 queries). NFCorpus is near zero (**0.015** nDCG). Overall accuracy **0.006** vs BM25 **0.590** and E1 **0.469**.

### How to read E3 vs E2

- E3 answers whether the JEPA encoder, **without** contrastive training, is already a search model. **No.** Span pretraining alone does not produce query–passage geometry on this stack.
- E2 at **0.459** is **far** above E3 (**0.006**). Almost all retrieval ability on E2 comes from the **pair-training stage**, not from exporting the pretrained weights as-is.
- E2 still **below** E1 means JEPA pretrain + full-strength fine-tune did not beat training from scratch—but E3 rules out the story “pretrain was great and fine-tune ruined it.” Pretrain was not search-ready; fine-tune did the real work and still did not fully match scratch.

### Implications

1. **Do not** eval `jepa/best` as a product checkpoint. **Do not** spend 2b GPU on JEPA-only deployment.
2. **Default next training run:** E1-style **conv-w-sw on ~2M pairs** (2b) unless a **revised** JEPA recipe beats E1 on screening after code/recipe changes (E4/E5, gentler hand-off, interleaving)—not another Wikipedia-only monolithic pretrain as run here.
3. JEPA internal val (~0.004) and collapse monitors during pretrain **do not** predict this harness. Training val on pairs during E2 was also misleading vs SciFact; E3 is the extreme case: zero BEIR signal from pretrain-only weights.

Eval JSON: `artifacts/phase2/conv-w-sw/jepa-eval.json`. Rank command includes all three rows (see [Compare scores yourself](#how-i-decide-if-a-model-is-good)).

---

## What is still open in Phase 2

| Track | Meaning | Status |
| --- | --- | --- |
| **2a** | Tweaking learning rate, temperature, and similar settings on the cheap dataset | Not started |
| **2b** | Retrain on ~2M pairs once settings are chosen | Waiting |
| **2c** | Compress weights for smaller downloads | Not started |
| **2d** | Faster search, smaller indexes, optional keyword + dense mix | Not started |

**Learning rate** is how big each training step is. **Temperature** is how sharply pair training prefers the right passage over near-misses.

### Training data size

| Stage | Training pairs (approx.) | Chunk length | Role |
| --- | ---: | ---: | --- |
| **Screening** (where E1/E2 ran) | ~0.9M (`data/`) | 128 | Cheap comparisons: JEPA yes/no, learning rate / temperature (2a). |
| **Confirmation** (**2b**) | ~2M (`data/phase2/` planned) | 128 | Same **eval** as Phase 1.1; more Wikipedia, GooAQ, StackExchange, NLI, Quora in the **train** mix ([ROADMAP.md](ROADMAP.md#2b-confirm-on-2m-pairs)). Roughly **2×** wall-clock per run vs screening. |
| **Scale** (after lock) | ~4–5M | 256 | New test setup — compare only to other scale runs ([SCALE.md](SCALE.md)). |

E1 at **0.469** and E2 at **0.459** are **screening** scores. The lists below say what must be tested or built **before** the ~2M-pair run (2b). Serving work that can wait sits under “Later.”

**2b rules:** reuse the tokenizer and held-out test files from `data/`. Extra Wikipedia train articles must not leak into the existing test set. When the data folder differs, compare 2b eval to Phase 1.1 **without** `--same-harness-only` (the train files change; the test files stay the same).

---

## Baseline model (E1: pair training only)

This is **conv-w-sw** trained only on question–passage pairs. Screening score: **0.469**.

### Training

**Learning rate and temperature (2a)**

- **What:** Try a smaller and a larger step size, then a slightly different temperature, on the cheap `data/` set.
- **Why:** Wide models often need a narrower learning-rate window. The current start is `3e-4`, two passes over the pairs, temperature `0.05`.
- **Test:** Screen on `data/` only. Try `1e-4` and `6e-4`, then temperature `0.03` with the better learning rate ([ROADMAP.md](ROADMAP.md#2a-screen-training-settings-on-data)). Do not stretch training longer here: 2b already adds more steps because there are more pairs. `6e-4` can blow up (the linear-w-sw check already showed a weaker score at that rate).
- **Done when:** One learning rate and one temperature are written down for the 2b baseline run.

**One extra epoch on 2b, only if the check score is still rising**

- **What:** After the 2b train, look at the validation curve. Add a third pass only if that score is still climbing.
- **Why:** Screening uses **2 epochs**. Copying a longer schedule from `data/` onto ~2M pairs would mix two different questions.
- **Test:** No extra screening run. Watch the 2b curve.
- **Done when:** The 2b recipe says “2 epochs” or “3 epochs,” based on that curve.

**GradCache for a larger pair-training batch** — see Efficiency. Batch size is a training knob: every other item in the batch is a wrong answer unless it shares the query’s group, so a bigger batch makes the task harder.

**Checkpoint averaging and merging** — see Accuracy. After training, average saved weights instead of trusting one Wikipedia-picked checkpoint.

### Inference

Nothing in serving (index format, hybrid search, faster lookup) has to be in place before 2b. Those choices need a finished float checkpoint from the big run.

### Efficiency

**One training job at a time on the GPU**

- **What:** Before a long job, check that no other train is already using the GPU.
- **Why:** A second pair-training process ran out of memory and risked damaging checkpoints.
- **Test:** `pgrep` / `nvidia-smi` before 2b. No model eval needed.
- **Done when:** The 2b start notes show a free GPU.

**GradCache: large contrastive batch that still fits in memory**

- **What:** **GradCache** ([https://arxiv.org/abs/2101.06983](https://arxiv.org/abs/2101.06983)) splits a large batch (for example 512) into small chunks that fit in 8 GB of GPU memory, while still computing the pair-training loss over the whole batch. That loss can also include the negative queue. Same-group passages are masked in both the batch and the queue.
- **Why:** In contrastive training every other item in the batch acts as a wrong answer, so batch size sets how hard the task is. Passages from the same group (same article, or the same positive text when no id is present) are not treated as wrong answers. Today pair training uses batch 64. A larger batch gives more wrong answers per step, without needing a bigger GPU.
- **Test:** Needs code. Screen on `data/`: current batch 64 vs a large GradCache batch. Same harness eval.
- **Done when:** GradCache is implemented, the screening comparison is run, and the better batch size is chosen for 2b.

### Accuracy

**Pick checkpoints with outside tests in mind**

- **What:** When saving “best,” blend the Wikipedia check with a small fixed sample of SciFact / NFCorpus questions.
- **Why:** Today the save rule uses ~512 Wikipedia questions only. SciFact and NFCorpus are invisible at save time. E2 looked strong on that Wikipedia check and still lost on SciFact after the full test.
- **Test:** Build the blend **before** 2b. A short screening train on `data/` is enough to see that the saved checkpoint is no longer chosen from Wikipedia alone. Full harness eval still decides the winner.
- **Done when:** `train` (and pretrain, for the JEPA model) can save using that blend, and a screening run has used it.

**Two or three seeds on the final screening comparison**

- **What:** Retrain the shortlisted recipes with extra random starts, then compare averages.
- **Why:** One seed cannot tell a real ~1 point gap from luck. The limitations section already says this.
- **Test:** After 2a (and after the JEPA screening recipes), run 2–3 seeds on `data/` for the recipes that will go to 2b. Same harness eval each time.
- **Done when:** The recipe chosen for 2b has an average score, not a single-seed score, or the gap vs the other recipe is clearly larger than ~0.01.

**Checkpoint averaging (model soups)**

- **What:** Average the weights of the last few checkpoints, or of runs that used different random starts. This is called a **model soup** ([https://arxiv.org/abs/2203.05482](https://arxiv.org/abs/2203.05482)). Search still uses one model; the average is free at inference.
- **Why:** Averaging tends to help most on unfamiliar data. It also reduces dependence on picking one checkpoint from the Wikipedia check set.
- **Test:** Cheap. Before 2b, take a screening run’s last few checkpoints (or the 2–3 seed runs) and average them. Compare the soup to the single saved checkpoint on the same harness.
- **Done when:** The 2b recipe says whether the shipped float model is one checkpoint or a soup, based on that screening comparison.

**Model merging across data groups**

- **What:** Train one shared base first. Fine-tune copies on different data groups (for 2b: Wikipedia, GooAQ, StackExchange, NLI, Quora). Average the copies’ weights. The average can be weighted, for example more science if outside-topic scores lag.
- **Why:** Mixed training can let one source dominate. Separate fine-tunes plus an average is another way to keep each source’s skill.
- **Key condition:** Every copy must start from the **same** checkpoint. Averaging models trained separately from scratch does not work.
- **Risk:** If two datasets pull the same weights in opposite directions, a plain average blurs both. **Task arithmetic** ([https://arxiv.org/abs/2212.04089](https://arxiv.org/abs/2212.04089)) and **TIES-merging** ([https://arxiv.org/abs/2306.01708](https://arxiv.org/abs/2306.01708)) are ways to handle that clash.
- **Test:** Screen on `data/`: one model fine-tuned on all pair data mixed, vs the same data split into 2–3 groups, fine-tuned separately from the same base, then averaged. Same harness.
- **Done when:** Before 2b, the recipe says whether 2b uses mixing or merging.

### Later (after the big run)

- Richer pairs **are** 2b itself: build `data/phase2/` (~2M pairs, 128 tokens) and train **conv-w-sw** with the 2a recipe. Re-eval on the same SciFact / NFCorpus / Wikipedia tests. Data prep needs `PAIR_CAPS` / `prepare` changes. About 1.5–3 h GPU per full train. ~925k pairs is the screening size; a 6-layer model may only show extra headroom with more kinds of pairs.
- Harder wrong passages during pair training (passages that look like the right answer). Needs new code. Better after the recipe is locked, not on tiny screening runs.
- Longer chunks (256 tokens) and ~4–5M pairs: Scale, after Phase 2 lock ([SCALE.md](SCALE.md)). New test setup.
- Weight compression (2c): ternary on the **2b float** checkpoint, not on screening leftovers.
- Index format sweep (float32 / int8 / binary): CPU eval after the 2b checkpoint. No retraining.
- BM25 hybrid (2d): retrain the 2b leader with `--sparse`, then sweep the mix. Earlier hybrid indexes were around 2 GB. Do this after 2b accuracy is known.
- Faster search (approximate nearest neighbour) only if brute-force search is too slow on the VM. On this harness, search is ~80 ms median vs encode ~2–3 ms.

---

## JEPA model (pretrain, then pair training; E2/E3 and successors)

This is the same **conv-w-sw** shape, with a JEPA pass first. E2 screening: **0.459**. **E3: 0.006** — pretrain-only is not viable for search ([E3 results](#results-e3-jepa-pretrain-only)). No JEPA recipe has beaten E1 **0.469** yet.

### Training

**E3 — done (pretrain-only harness)**

- **Outcome:** **0.006** accuracy. Pretrained weights alone are not a retrieval model on this harness.
- **Artifact:** `artifacts/phase2/conv-w-sw/jepa-eval.json`.

**Gentler hand-off from pretraining to pair training**

- **What:** After JEPA, train on pairs more softly: lower learning rate such as `1e-4`, fewer than 2 epochs, or freeze the lower layers at first.
- **Why:** E2 used the same pair recipe as training from scratch (2 epochs at `3e-4`). E3 shows fine-tune is **mandatory**; gentler hand-off is only worth screening if a future pretrain variant shows non-zero E3 or beats E1 after FT—not to “save” the current `jepa/best`.
- **Test:** After E3, short screening runs on `data/`. Compare each hand-off to E1 on the same harness. Only a recipe that beats E1 on screening goes to 2b.
- **Done when:** One hand-off recipe is chosen (or E3 shows the pretrained encoder is too weak to bother), and the choice is written down.

**Pretrain on broader unlabeled text**

- **What:** JEPA reads plain chunks: title + body, **128 tokens**, overlap **32** ([`chunking.py`](src/mini_embed/chunking.py)). Today those chunks are Wikipedia train articles only. Pair training also sees GooAQ, NLI, MS MARCO, Natural Questions, StackExchange, and Quora.
- **Why:** Pretraining on the same text as the pair data is not harmful. It just adds less, because it shows the model no new information. Broader unlabeled text is where JEPA should pull ahead. The 2b mix already plans more Wikipedia and more of those other sources. Pretrain should see that broader unlabeled text too (passage text from answers and posts is enough; JEPA does not need the question side).
- **Test:** Before 2b, extend `train_chunks.jsonl` (prepare / backfill) and run one screening pretrain on the broader text, still evaluated on the **same** harness. Never pretrain on SciFact or NFCorpus documents: those sets are the outside-topics test.
- **Done when:** 2b pretrain chunks include more than Wikipedia train articles, the manifest records source counts and the chunk file hash, and SciFact / NFCorpus docs are still absent from train chunks.

What makes a chunk source a good JEPA fit: passage-length prose, local meaning (the surrounding words actually hint at the hidden span), overlap with text we will search, a document-level split so tests stay clean, and the same dataset pinning as [`data.py`](src/mini_embed/data.py).

| Source | Text to chunk | JEPA fit |
| --- | --- | --- |
| **Wikipedia** | Article windows | **Best** for the current harness |
| **MS MARCO** | Selected `passage_text` | **Strong** |
| **GooAQ** | `answer` strings | **Good** |
| **Natural Questions** | `answer` passages | **Mixed** — often short |
| **StackExchange** | `post` fields | **Good** |
| **NLI** | `positive` | **Weak** — mostly one–two sentences |
| **Quora** | Duplicate question text | **Weak** — short |

Skip query-only strings (too short) and huge generic web crawls until chunking matches what the app indexes.

**Strong anti-collapse signal, and log the spread**

- **What:** Anti-collapse is the extra training rule that stops every chunk from getting the same fingerprint. The first recipe used **VICReg** at batch **32**. **conv-w-sw** uses **384** numbers per fingerprint. A batch of 32 is a weak view of 384 dimensions. Fixes: a larger effective batch, gradient accumulation (several small batches before one weight update), or anti-collapse on a shorter projected vector.
- **Why:** If fingerprints collapse, search cannot tell chunks apart. Pretrain batch 32 was chosen for 8 GB of GPU memory (student, slow-moving teacher copy, and predictor together). Pair training stays at batch 64.
- **Test:** Screening pretrain on `data/`. Log **effective rank** (how many independent directions the fingerprints use) and **mean pairwise cosine** (how alike the fingerprints are; near 1 means collapse). Stop a run if rank falls or cosine climbs toward 1.
- **Done when:** A screening pretrain logs those two numbers for the whole run, and the anti-collapse setup is one of the stronger options above, not batch-32 VICReg alone.

**Masking and anti-collapse screening (E4 / E5)**

- **What:** E4 tries other anti-collapse rules. E5 tries span vs sentence masks, and the mask ratio. The first recipe used a **25%** contiguous span. Details: [JEPA.md](JEPA.md).
- **Why:** Those knobs were starting points, not tuned values.
- **Test:** Screening on `data/` only if revisiting JEPA after E3 failure—not urgent. Each pretrain is ~2+ hours on the current chunk count, so run a small set, not a full grid.
- **Done when:** One mask setup and one anti-collapse setup are chosen for any later JEPA run.

**Interleaved training: slices, then JEPA, then pair training**

- **What:** Split the data into slices. For each slice, run JEPA pretraining, then contrastive refinement (pair training), then move to the next slice. E2 did the opposite: ~37k JEPA steps on the whole `train_chunks.jsonl`, then ~29k pair-training steps at full strength.
- **Why:** The goal is to build clearly defined topic directions from the start: notes on the same subject lining up along a shared direction, different subjects clearly apart. The hope is that the space is shaped as it grows, instead of trying to reshape it only at the end. Neither stage then drifts far before the other pulls it back. E2’s sequential recipe let full-strength pair training reshape everything after JEPA had finished.
- **Risk:** Tug-of-war. With large blocks, each stage can partly undo the other. Smaller blocks are smoother. **Block size** (how much data sits in one slice) is a knob to note on every alternating run.
- **Test:** Low priority until some screening pretrain improves on E3 or post-FT beats E1. When that happens, three runs on the same harness and `data/`:
  1. **(a)** E2 as is: all JEPA, then all pair training.
  2. **(b)** Alternating blocks per slice: JEPA on the slice, then pair training on the matching pairs, then the next slice.
  3. **(c)** Combined loss every step: `loss = JEPA + w × contrastive`, with `w` starting low and rising over training. That is a smooth version of “meaning first.” LLM-JEPA combines losses this way ([https://arxiv.org/abs/2509.14252](https://arxiv.org/abs/2509.14252)).
- There is no single interleaved command today. For (b), chain `pretrain` and `train --init`, with a **new output folder per round**. Chunk slices today mean filtering JSONL or staged data dirs. (c) needs a combined trainer; that is new code.
- Screening (~0.9M pairs, ~1.2M chunks) is the right place for this comparison. E2 does **not** prove interleaving fails: it was never run. The ~2M run is where slices by source make more sense, if a screening variant earns it.
- **Done when:** All three harness scores, plus the topic-direction logs, sit next to E1 **0.469**, and the winning schedule (and block size, for (b)) is written down. Skip the comparison only if E3 shows the JEPA encoder is not usable.

**Version pretrain output folders**

- **What:** Each pretrain writes to its own folder. Scripts should refuse to overwrite a finished run.
- **Why:** The duplicate pretrain wasted ~2¼ hours and overwrote weights.
- **Test:** Dry-run the train scripts with two different `OUT` paths. No harness eval needed.
- **Done when:** A second pretrain cannot clobber the first, including any 2b pretrain.

**GradCache on the pair-training stage** — same item as the baseline model. After JEPA, pair training still uses batch 64 unless GradCache screening picks a larger batch.

**Checkpoint averaging and merging** — see Accuracy. For this model, the JEPA-pretrained checkpoint is the natural shared base for later copies.

### Inference

Nothing in serving has to be in place before 2b. E3 is an eval of the pretrained checkpoint; that sits under Training, not under ship-time search.

### Efficiency

**Do not run the same pretrain twice**

- **What:** Use `PRETRAIN_ONLY=1 ./scripts/train_phase2_jepa.sh` when I only need the E3 checkpoint, then `./scripts/train_phase2_jepa_ft.sh` if pair training should follow.
- **Why:** The first E2 attempt paid for two full pretrains.
- **Test:** Follow the scripts; check the output folder before starting.
- **Done when:** E3 and any revised E2 each have one pretrain folder.

**Gradient accumulation on pretrain** (same work as the anti-collapse item)

- **What:** Add up several batch-32 steps before updating weights, so the effective batch is larger.
- **Why:** Helps both memory (8 GB) and the weak VICReg signal at batch 32 vs 384 dims. At 2b there are more chunks, so more steps per pass; stable updates matter more.
- **Test:** One screening pretrain with accumulation on, collapse metrics logged.
- **Done when:** The 2b JEPA recipe names the effective batch size.

**One GPU job at a time** — same rule as the baseline model.

**GradCache on pair training** — same screening as the baseline: batch 64 vs a large GradCache batch, same harness. Done when that comparison has chosen the 2b pair-training batch size for this model too.

### Accuracy

Same two items as the baseline, because both models share the save rule and the single-seed limit:

- Checkpoint blend of Wikipedia checks and a small fixed BEIR sample, implemented before 2b.
- 2–3 seeds on the screening recipes that will go to 2b, so a ~1 point gap can be trusted.

E3’s harness score is the first accuracy read on the JEPA encoder alone.

**Topic-direction checks**

- **What:** Two logs, run on E3 and on each of the three interleaving variants, across training:
  1. Embed a few hundred Wikipedia chunks with known topics (titles or categories). Check that same-topic chunks sit closer than different-topic ones. A simple clustering score, or a 2D plot, is enough.
  2. Share of variance carried by the top directions, plus **effective rank** and **mean pairwise cosine** (already named under anti-collapse).
- **Why:** The goal is topic directions from the start. Pair training also pushes non-matching items apart. That spread is called **uniformity** (Wang & Isola 2020, [https://arxiv.org/abs/2005.10242](https://arxiv.org/abs/2005.10242)). The question is whether JEPA and pair training agree on the shape of the space. These logs show that. Search scores alone do not.
- **How to read them:** If E3 shows clear topic structure but weaker search scores, JEPA is learning the right thing, and the hand-off to pair training is where it is lost. If E3 has neither topic structure nor search skill, fix pretraining before more pair-training recipes.
- **Test:** After E3, run the checks on `jepa/best`. Then log them during (a), (b), and (c). Same Wikipedia chunks every time, so the plots compare.
- **Done when:** E3 and each of the three variants have the clustering (or 2D) result and the rank / cosine / top-direction logs written next to the harness scores.

**Checkpoint averaging and model merging** — same two items as the baseline. Extra rule for this model: every merged copy must start from the same JEPA-pretrained checkpoint (or the same post-JEPA pair-trained base). Do not average models that started from scratch on their own.

### Later (after the big run)

- If a revised JEPA recipe wins screening, run pretrain on `data/phase2/` train chunks, then pair training on ~2M pairs with the chosen hand-off. Same test harness. Compare to the baseline 2b run.
- If SciFact is still the weak spot after 2b, a small capped scientific-abstract chunk stream (PubMed or similar) is a later data trial. Not wired in the repo today. Still evaluated on the same harness. Never use SciFact / NFCorpus **test** docs as train text.
- Interleaved slices by 2b source (Wikipedia chunks, then Wikipedia pairs, then GooAQ / MS MARCO passage chunks, then those pairs), if a screening variant earned it.
- Reversing the order of contrastive batches: likely little effect when the data is shuffled. Order only matters if batches differ on purpose, for example easy pairs first and harder pairs later (a **curriculum**). Later option, not a pre-2b test.
- Compression, index format, hybrid search, and faster lookup: same as the baseline “Later” list, on whichever float recipe wins 2b.

---

## Before the big run

Do these in order. Stop a JEPA step only when its own “done when” says the encoder is not worth more GPU — then still finish the baseline items.

1. ~~Run **E3**~~ **Done** — **0.006**; topic-direction checks on `jepa/best` are optional forensics, not a gate.
2. Run topic-direction checks on E3 only if diagnosing *why* pretrain collapsed for retrieval (optional).
3. Make pretrain output folders unique so a second run cannot overwrite the first.
4. Check the GPU is free before every long job.
5. Implement checkpoint saving that blends Wikipedia checks with a small fixed BEIR sample.
6. Screen baseline learning rate and temperature on `data/` (2a).
7. Implement GradCache and screen pair-training batch 64 vs a large GradCache batch on `data/`. Use the winner for both models’ 2b pair training.
8. If E3 is usable: screen a gentler JEPA hand-off (`1e-4`, fewer epochs, or frozen lower layers at first).
9. If E3 is usable: three-way interleaving comparison on `data/` — (a) E2 sequential, (b) alternating blocks per slice (note block size), (c) combined loss with rising `w`. Log the topic checks on each.
10. Strengthen JEPA anti-collapse (larger effective batch, accumulation, or a shorter projection) and keep logging effective rank and mean pairwise cosine.
11. Screen a small E4 / E5 set (anti-collapse and masking) if step 8 is still in play.
12. Build broader unlabeled train chunks for JEPA (2b sources; never SciFact / NFCorpus docs). Same-text pretrain is allowed; broader text is where JEPA should add more.
13. Screen checkpoint averaging (last few checkpoints or different-seed runs) on `data/`.
14. Screen mixed pair training vs 2–3 group fine-tunes from the same base, then averaged. For the JEPA model, that base is the JEPA checkpoint. Decide mixing vs merging for 2b.
15. Re-run the recipes that will go to 2b with 2–3 seeds.
16. Start **2b** (~2M pairs) with the written recipes. Leave compression, index format, BM25 hybrid, and contrastive-batch curriculum until after that run.

---

## Sources

| Item | Path |
| --- | --- |
| E1 eval | `artifacts/phase1_1/conv-w-sw-eval.json` |
| E2 eval | `artifacts/phase2/conv-w-sw/jepa-ft-eval.json` |
| E3 eval | `artifacts/phase2/conv-w-sw/jepa-eval.json` (accuracy **0.006**) |
| Pretrain log | `artifacts/phase2/conv-w-sw/jepa/pretrain.log` |
| Fine-tune log | `artifacts/phase2/conv-w-sw/jepa-ft/train.log` |
| Train scripts | `scripts/train_phase2_jepa.sh`, `scripts/train_phase2_jepa_ft.sh` |
| E3 eval script | `scripts/eval_phase2_jepa_e3.sh` |

Accuracy formula and phase definitions: [PHASES.md](PHASES.md).
