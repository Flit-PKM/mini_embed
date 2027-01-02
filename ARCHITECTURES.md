# Architectures — a walkthrough of the pipeline

This project turns text into **search fingerprints**: lists of numbers where **similar meaning → similar numbers**. A question and a note chunk each get one fingerprint; search ranks chunks by how close the question’s fingerprint is to each chunk’s.

Phase 1 trained dozens of **near-identical pipelines** that each change **one** design choice. That way we can say “this knob helped on Wikipedia titles” or “this knob hurt on medical abstracts” without guessing. Results live in [REPORT_PHASE1.md](REPORT_PHASE1.md); process in [PHASES.md](PHASES.md); commands in [RUNBOOK.md](RUNBOOK.md).

Below we follow **one path from raw text to a searchable vector**, explain **why each stage exists**, **how it behaves**, and what each **named variant** is trying to learn.

---

## The pipeline at a glance

```text
Text
  → split into pieces the model can chew (tokens)
  → optional: blur nearby pieces together (conv stem)
  → repeat several times: “who should listen to whom?” (mixer) + “refine each piece” (feed-forward)
  → squash all pieces into one summary vector (pooling)
  → normalize length so only direction matters (cosine search)
  → store in index; at query time, compare query vector to chunk vectors
```

Training teaches the whole chain with **contrastive learning**: show the model a query and the passage that *should* match, push their fingerprints together, and push unrelated passages apart. Optional steps add **compression** (ternary weights) for a smaller download and faster CPU serving.

The **default stack** (“float”) uses four processing rounds, attention as the mixer, learned “you are the 3rd word” tags, **sphere-style** updates inside each round, then **average pooling**. Queries and documents share the same encoder.

---

## Baselines — what are we beating?

These are not contenders to ship; they anchor the scoreboard.

**BM25** — Think of a classical search engine: count matching words, penalize common words, prefer short docs. **Why we care:** it needs no training and is surprisingly hard to beat on exact wording (titles, rare terms). **How it works:** no neural net—just statistics on tokens. If our learned model can’t approach BM25 on word-heavy tasks, the fancy pipeline isn’t earning its keep.

**untrained** — Same wiring as float but **random** numbers inside. **Why:** separates “the architecture can express good search” from “training actually filled in the weights.” **How:** run the full pipeline without learning; scores should be awful. Everything above this line is “did training work?”

---

## Core encoder — the default “float” design

### What this stage is

The **encoder** is the repeated middle of the pipeline: each token becomes a rich internal description that has **context** (not just dictionary definition). After all rounds, those descriptions get pooled into one vector per chunk.

### Why it’s shaped this way

Search needs **context** (“bank” near “river” vs “interest”), **order** (“not good” vs “good not”), and a **single fingerprint** per chunk for fast comparison. Transformers became the default because they let every word look at every other word; we trim that recipe for small CPU deploy.

### How the default (“float”) does it

- **Shared encoder** for queries and documents: one set of weights, trained so question and answer text land in the same “space.” Simpler to ship and index; assumes queries and passages are similar enough in style.
- **Four layers:** each layer is one round of mixing + refinement. More layers = more rounds of context building; fewer = faster but shallower.
- **Attention mixer:** each position asks “which other words matter for me right now?” and blends their descriptions. Good for long-range links (title word ↔ body word).
- **Learned position tags:** each slot gets a learnable “I am position 7” hint so order is explicit.
- **Sphere updates:** after each attention/refinement step, representations are nudged on a **unit sphere**—direction carries meaning, length is controlled. **Why try this:** retrieval uses cosine (angle only); keeping internals sphere-like can match that geometry during training.
- **Final normalize:** the pooled vector is length-normalized for cosine search.

### Variant: **no-sphere**

**What:** Same layers and attention, but internal updates look like a standard residual network: add change, normalize, **only** normalize at the very end for search.

**Why test it:** Sphere constraints are unusual; maybe ordinary training is easier or generalizes better.

**How it differs in behavior:** magnitudes can grow or shrink inside the stack; only the exported fingerprint is forced to unit length. A sanity check on whether the sphere trick is load-bearing for accuracy.

---

## How tokens mix — the “mixer”

The mixer answers: **when updating one word’s description, which other words should it listen to?**

### Default: full attention

**Why:** a word in the middle of a paragraph might need the title, a negation five tokens back, or a defined term twenty tokens ahead. Full attention allows any-to-any lookups in one step.

**How:** each position builds a weighted average of all other positions; weights come from learned compatibility scores (and masks for padding).

### **conv**

**What:** Replace global attention with a **small local window** (default width 3): each position only blends itself and immediate neighbors, then a mix across channels.

**Why:** Local patterns (phrases, short quotes) might be enough for retrieval; local ops are cheaper and feel closer to “n-gram” search.

**How:** Like passing a short sliding stencil over the sentence—no direct “word 1 talks to word 50” in one hop; information spreads by stacking multiple layers.

### **conv-k5**

**What:** Same as conv, window width **5**.

**Why:** Wider stencil = slightly more context per layer without full attention cost.

**How:** One hop sees two more neighbors on each side than conv; still local, not global.

### **linear**

**What:** An attention-like mix that **does not materialize a full pairwise table** over the sequence.

**Why:** Speed and memory on longer chunks; different approximation of “who listens to whom.”

**How:** Uses a mathematical trick so global blending happens without storing every word×word score explicitly—handy when sequences are long, with tradeoffs in what interactions are easy to represent.

### **hash**

**What:** **Skip the deep stack.** Map each token (and pairs of adjacent tokens) through a lookup table, then **average** the vectors.

**Why:** Upper bound on speed and simplicity—if this works, you don’t need depth; if it fails, depth or attention buys something real.

**How:** No rounds of context building beyond “this token” and “this bigram”; order is weak except through adjacent pairs. Extremely fast encode; limited ability to glue distant ideas.

---

## Where words sit in the sentence — position

Mixers need to know **order**. “Dog bites man” and “man bites dog” share words but not meaning.

### Default: learned absolute positions

**Why:** Tell each slot “you are index *k*” with a trainable tag added to the token description.

**How:** A table of position vectors added before mixing; the model learns what “slot 3” tends to imply.

### **relpos**

**What:** Keep attention, but add a bias based on **distance** between two positions (learned per attention head), not only absolute slot IDs.

**Why:** Many patterns are about **relative** spacing (next word, two words ago) rather than “exactly position 41.”

**How:** When word *i* looks at word *j*, their score gets an extra bump from a learned function of *i − j*. With **conv** or **linear** mixers, the same relative table is aggregated into each token (mean over valid keys) before the stack—so Phase 1.1 can pair `--rel-pos` with `--mixer conv|linear`.

### **rope**

**What:** Bake position into attention by **rotating** pieces of the query/key descriptions as a function of index.

**Why:** Popular modern recipe; often generalizes well without a big position embedding table.

**How:** No separate “position vector add”; rotation mixes position into the same features used for matching. Distance tends to show up as predictable angle changes.

### **alibi**

**What:** A **fixed** rule: farther-apart pairs get their attention scores pushed down before softmax.

**Why:** Test whether hand-designed distance decay works as well as learned position tables—fewer parameters, strong inductive bias.

**How:** No learned position embeddings; only a distance-based penalty on attention logits. Nearby words get an easier path to strong influence.

---

## Local blur before the main stack — **convstem**

**What:** Before the four main layers, run one **light local convolution** along the sequence (same idea as conv mixer’s neighborhood blend, but at the entrance).

**Why:** Real text has sticky local structure (phrases, multi-token names). Giving the model a cheap “smear nearby tokens once” step can help attention focus on harder global links later—like reading words in syllable groups before parsing the sentence.

**How:** Each position becomes a blend of neighbors; then the usual attention layers run on that pre-blurred sequence. Often pairs well with attention without paying for full depth twice.

---

## Capacity — how big and how deep

More parameters can memorize nuanced patterns; fewer force compression and speed.

### **wide**

**What:** **Six** layers and **wider** hidden size (384 vs 256).

**Why:** Retrieval may need more “room” to separate topics and entities; accuracy often climbs until cost bites.

**How:** Same recipe per layer, more neurons and one-third more layers—slower encode, larger download, stronger cross-topic scores in past runs.

### **shallow**

**What:** **Two** layers instead of four.

**Why:** How much depth is mandatory once you have attention?

**How:** Half the processing rounds; faster, less chance to integrate distant context.

### **narrow**

**What:** Thinner internal width (128).

**Why:** Minimum viable embedding size for your index and bandwidth.

**How:** Smaller matrices everywhere; final vector still projects to the same search dimension configured for that run, but with less internal capacity.

### **loops2**

**What:** Run the **same four layers twice** reusing the **same weights** (eight effective passes, four unique layers).

**Why:** Extra depth without doubling storage—tests whether “more passes with shared rules” beats “more unique layers.”

**How:** Output of block 4 feeds block 1 again; like re-reading the same page twice with one brain.

### **heads-8**

**What:** **Eight** attention heads instead of four at the same width.

**Why:** Heads are parallel “views” (syntax vs entities vs keywords); more heads can specialize without widening the model.

**How:** Each head computes its own attention pattern; results are stitched back together.

### **ffn-512**

**What:** Smaller **refinement MLP** inside each block (512-wide hidden vs 1024).

**Why:** Attention mixes tokens; the MLP **refines each position afterward**. Shrinking it tests how much non-linear “thinking per word” retrieval needs.

**How:** Less capacity in the “process each token after mixing” step; parameters and compute drop.

---

## One vector per chunk — pooling

After processing, every token has a rich vector; search needs **one** fingerprint per chunk.

### Default: **mean pooling**

**Why:** democratic summary—every word votes equally in the final fingerprint. Stable and hard to overfit to one slot.

**How:** Average all token vectors (respecting real tokens vs padding).

### **pool-cls**

**What:** Add a dedicated **summary slot** at the start; train it like a word whose job is “represent the whole passage.”

**Why:** Classic recipe in language models—the model can learn to push global info into that slot.

**How:** Prepend a special token; after all layers, **only** that slot’s vector is exported (other tokens discarded for search).

### **pool-max**

**What:** For each number in the vector, take the **maximum** across tokens.

**Why:** Highlights the strongest activations anywhere—“if *any* word shouted this feature, carry it forward.”

**How:** Sensitive to peaks, blind to weak consensus; can help keywords, hurt nuance.

### **pool-first-last**

**What:** Average only the **first and last** real tokens.

**Why:** Titles/leads and endings often carry gist; cheap heuristic for “head + tail” structure.

**How:** Ignores middle unless attention already moved that info to ends.

### **pool-attn**

**What:** Learn a **weighted average**—the model picks how much each token counts.

**Why:** Let training decide if titles, verbs, or entities should dominate the fingerprint.

**How:** A small learned scorer assigns weights over tokens; weighted sum becomes the chunk vector.

---

## Refinement inside each block — feed-forward

Attention **mixes** information across words; the feed-forward block **refines each word’s vector on its own** afterward (non-linear transform).

### Default: two-layer MLP with GELU

**Why:** Mixing alone is mostly linear weighted sums; MLP adds capacity to squash/stretch features per position—standard in transformers.

**How:** Each token vector passes through expand → nonlinearity → contract within the block.

### **swiglu**

**What:** Swap the MLP for a **gated** variant (SwiGLU): two pathways, one gates the other.

**Why:** Common in recent LLMs; often better quality per parameter at similar compute.

**How:** Different shape of intermediate size for the same block width; may need different learning dynamics.

### **no-ffn**

**What:** **Remove the MLP**; only attention + norms/sphere steps remain.

**Why:** Ask bluntly: for **search**, is cross-word mixing enough, or is per-token refinement essential?

**How:** Lighter blocks; less per-position “thinking” after each mix.

---

## Two encoders — **asymmetric**

**What:** **Separate weights** for queries vs documents instead of one shared encoder.

**Why:** Queries are short, telegraphic; documents are longer and descriptive. Dedicated encoders can specialize (“question voice” vs “paragraph voice”) at the cost of **doubling** model size to ship.

**How:** Training still pulls matching pairs together, but query text goes through tower A and passage text through tower B. Search uses query tower on questions and document tower when indexing.

---

## A keyword side channel — **sparse**

**What:** Alongside the dense fingerprint, predict **which vocabulary tokens matter** for this chunk (a sparse bag-of-words-style signal).

**Why:** Dense vectors can miss exact rare strings; an explicit lexical channel can behave more like BM25 on keywords. **Hybrid search** blends dense cosine with sparse overlap (see REPORT—not a second model, same training run).

**How:** After token processing, an extra head scores token importance; at index time you can store both dense vector and sparse token weights. Ranking can weight the two signals.

---

## Shorter fingerprints later — **matryoshka**

**What:** Train so the **first 64 and 128 dimensions** of the 256-d vector are **also** good for search on their own, not only the full vector.

**Why:** You might want a smaller index tier (mobile, cache) without training a separate tiny model.

**How:** Contrastive loss is applied to full vector **and** to prefixes during training—like nesting smaller searchable vectors inside the big one.

---

## Training recipe variants — same architecture, different homework

These don’t change the wiring; they change **how the model is taught**.

### **float-temp07**

**What:** Softer contrastive sharpening (temperature 0.07 vs 0.05).

**Why:** Temperature controls how aggressively the model punishes “almost right” negatives; softer can stabilize or hurt hard-negative learning.

**How:** Same pairs, different loss curve emphasis on hard vs easy mistakes.

### **float-bs256**

**What:** Larger batches (256 examples per step).

**Why:** More negatives per step can improve contrastive learning; fewer steps per epoch changes optimization.

**How:** Same architecture; each update sees more unrelated passages in the batch.

### **float-queue**

**What:** Remember a rolling buffer of recent document fingerprints as **extra negatives**.

**Why:** Rich negatives without fitting a giant batch in GPU memory.

**How:** After each step, enqueue document vectors; dequeue for contrast against new queries. Queued passages that share the query’s group id are skipped as negatives. **float-queue** scored poorly in Phase 1 (accuracy 0.308).

### **float-no-rare**

**What:** Train **without** Wikipedia pairs designed to teach **rare-word** retrieval.

**Why:** Measure how much “find the unusual token” depends on that curated slice of data.

**How:** Same model on `data/no-rare`; eval should use the same data harness for fair comparison.

Phase 1 grid rows use **two epochs**, **AdamW**, and weighted val checkpoint on title + rare recall unless noted.

---

## After training — **ternary** compression

**What:** Keep the **same graph**, but force internal weights toward **−1, 0, +1** and pack them tightly.

**Why:** Ship a **much smaller** bundle and run leaner on CPU while staying close to float accuracy.

**How:** Start from a strong **float parent** (you pick after ranking). Run extra training steps that quantize while still optimizing retrieval loss. **ternary** = shorter QAT; **ternary-full** = longer QAT (~full epoch of steps)—usually better accuracy, similar packed size.

Not a new architecture row in the grid; a **deployment pass** on top of the Phase **2** float parent (after Phase 1.1 rank).

---

## Phase 1.1 — factorial on a fixed stack

Phase 1 picked isolated winners (e.g. **convstem**, **relpos**, **pool-attn**, **conv** vs **linear**, **wide**, **swiglu** / **no-ffn**). Phase **1.1** tests whether they **compose**:

| Part | Locked value (all 8 runs) |
| --- | --- |
| Stem | `--conv-stem` |
| Position | `--rel-pos` (relative bias in attention; sequence-level bias if mixer is conv/linear) |
| Pooling | `--pool attn` |

| Axis | Options |
| --- | --- |
| Token mixer | `--mixer conv` or `--mixer linear` (default `float` uses attention—not in this grid) |
| Depth/width | 4×256 (suffix `d`) or `--dim 384 --n-layers 6` (suffix `w`) |
| FFN | `--swiglu` (suffix `sw`) or `--no-ffn` (suffix `nf`) |

Runs: `artifacts/phase1_1/<id>/` via [`scripts/phase1_1_combo_entries.sh`](scripts/phase1_1_combo_entries.sh). Compare to **`float`** (0.430) and Phase 1 singles. Results: [REPORT_PHASE1.md](REPORT_PHASE1.md#phase-11--combinations).

---

## How Phase 1 uses all of this

Each Phase **1** named run isolates **one** knob; [REPORT_PHASE1.md](REPORT_PHASE1.md) groups results by pipeline stage (**`float` listed first** in each section) and gives an **overall ranking**. Phase **1.1** is the factorial above. Phase **2** locks what you ship (float vs ternary-full, hybrid sparse weight, export bundle). [SCALE.md](SCALE.md) retrains that lock on longer chunks—**different harness**, not comparable scores to Phase 1 without matching data and length.

When reading numbers, only compare models trained and evaluated on the **same harness** (`data/` @ 128 for Phase 1). The pipeline stages above are the vocabulary for those rows—**what** changed, **why** we tried it, and **how** it alters the path from text to fingerprint.