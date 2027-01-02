# Dataset v2 — contrastive (refinement) training pairs

*Lab notebook for replacing the Wikipedia-made search pairs. JEPA still reads the same unlabeled chunks.*

Phase map: [PHASES.md](PHASES.md). Plan: [ROADMAP.md](ROADMAP.md). Chunking: [CHUNKING.md](CHUNKING.md). Commands today: [RUNBOOK.md](RUNBOOK.md). JEPA: [JEPA.md](JEPA.md).

**Status:** plan only. Nothing in this notebook is implemented yet. Decision date: **2 January 2027**.

**Depends on** [PR #5](https://github.com/Flit-PKM/mini_embed/pull/5) (`cursor/sentence-window-chunking-e571`). That pull request is open and not merged. This plan assumes its default chunker: one chunk per sentence, plus one neighbour sentence on each side, all from the shared code in [`src/mini_embed/chunking.py`](src/mini_embed/chunking.py). Do not start the build until that chunker is the one `prepare`, eval, and `index-note` actually use.

---

## Why I am replacing the old pairs

Today `prepare` writes Wikipedia search pairs from two functions in [`src/mini_embed/data.py`](src/mini_embed/data.py):

- `_article_pairs_and_chunks` builds **title → lead**, **first sentence → lead**, **title → every later chunk**, and **first sentence of a later chunk → that chunk**.
- `rare_train_pairs` builds **rare title word → the chunk that contains that word**.

I am dropping those five kinds of pair from **training**. Wikipedia **eval** queries (title and rare word) stay, so the scoreboard does not move. **JEPA pretraining data stays as it is:** unlabeled Wikipedia train chunks in `train_chunks.jsonl`. This notebook only changes the **pair** files used by contrastive `train`.

Three reasons, in plain language:

1. **First-sentence queries sit word for word inside their positive.** The lead chunk (and each later chunk) already contains that sentence. The model can score well by copying the query, which is a weak lesson for real search.
2. **Title → every later chunk is noisy.** A title names the whole article. A later chunk may be a side note, a list, or a section the title does not describe. Treating every such chunk as the right answer teaches a loose match.
3. **In-batch masking only hides identical positive text.** In [`train.py`](src/mini_embed/train.py), `PairDataset` sets `pos_keys` from `key_ids[positive]`, and `collate` passes those keys through. Two chunks of the **same** article have different text, so they act as each other’s **negatives**. The trainer then pushes apart passages that belong together.

Human pairs already in the mix (MS MARCO, Natural Questions, GooAQ, StackExchange duplicates, Quora) stay. NLI stays too, but in a smaller share: those rows teach “these two sentences mean the same thing,” which is a similarity task. Search pairs are the main lesson.

---

## Words I will use

| Term | Meaning in one sentence |
| --- | --- |
| **Passage** | One search chunk: a sentence plus its neighbour sentences, cut by the shared chunker. |
| **Query** | The short text a person (or a model acting as a person) would type to find that passage. |
| **Positive** | The passage that should match the query. |
| **Hard negative** | A passage that looks related but is the wrong answer. |
| **Group id** | The source document or article id, so every chunk of one note shares one label. |
| **BM25** | Classic keyword search. It needs no neural model. |
| **Round-trip filter** | Keep a made-up query only if an independent searcher can find the source passage again. |
| **Cross-encoder** | A slower model that reads the query and one passage together and returns a match score. |
| **Quantised** | A compressed copy of a language model, small enough to run on a modest GPU. |
| **Near-duplicate** | Text that is not byte-identical, but close enough that it would leak a test item into training. |
| **Harness** | The fixed test setup: data folder, chunking, and the [accuracy formula](PHASES.md#accuracy-ranking). |

---

## Rules that stay true for every step

- Write new files under `data/dataset_v2/`. Leave the current `data/` eval files alone unless a later rebuild of the harness is required by PR #5.
- Keep **document / article ids** on every passage and every pair.
- Never put SciFact, NFCorpus, FiQA, or any other BEIR **eval** text into training. Deduplicate against those corpora with both exact match and near-duplicate match.
- Wikipedia **val** and **test** articles (the hash split already in `article_split`) stay out of the train passage pool.
- Throughput and wall-clock time are **measure in the pilot**. This notebook does not quote a speed I have not run.
- Candidate datasets and models below are **candidates**. Re-read the licence on the day of the download and pin the revision in the manifest.

---

## Step 1 — Passage pool

**Purpose.** Collect the chunks that queries will point at. Mix Wikipedia with more note-like text, so the model does not only see encyclopedia prose.

**Inputs.**

- Wikipedia English train split already pinned in `DATASETS["wikipedia"]`: `wikimedia/wikipedia`, config `20231101.en`, revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. Licence on the Hub card: CC-BY-SA-3.0 and GFDL ([card](https://huggingface.co/datasets/wikimedia/wikipedia)).
- Shared sentence-window chunker from PR #5 (`chunk_note_texts` / `chunk_passage_texts` in `chunking.py`).
- BEIR eval corpora already pinned in `BEIR_DATASETS` (SciFact, NFCorpus, FiQA), used only as a **block list**.
- Extra **candidate** sources (licences checked 2 January 2027; re-check before download):

| Role | Candidate | What I would take | Licence (as checked) | Primary source |
| --- | --- | --- | --- | --- |
| Note-like Q&A | `flax-sentence-embeddings/stackexchange_title_body_jsonl` | Question title + body as one document | Card points at Stack Exchange dump, CC-BY-SA-4.0 | [Hub](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_body_jsonl), [dump](https://archive.org/details/stackexchange) |
| Note-like Q&A | `HuggingFaceH4/stack-exchange-preferences` | Question text and answer text, keep post ids | CC-BY-SA-4.0, with Stack Exchange attribution rules | [Hub](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences) |
| Technical docs | Official Python docs, or Hub mirror `fromziro/py-docs-2004` | Library / tutorial pages | PSF-2.0 ([Python licence](https://docs.python.org/3/license.html)); Hub mirror tags `psf-2.0` | [docs.python.org](https://docs.python.org/3/), [Hub](https://huggingface.co/datasets/fromziro/py-docs-2004) |
| Informal short text | `OpenAssistant/oasst1` | English assistant replies (note-like, not queries) | Apache-2.0 | [Hub](https://huggingface.co/datasets/OpenAssistant/oasst1) |
| Informal short text (weaker) | `google-research-datasets/go_emotions` | Reddit comments | Hub/GitHub Apache-2.0, but Reddit’s own terms still apply — treat as optional | [Hub](https://huggingface.co/datasets/google-research-datasets/go_emotions) |

Skip Reddit dumps with no clear licence. Skip any BEIR training copy of SciFact / NFCorpus / FiQA.

**What to do.**

1. Wait until PR #5 is merged (or work on that branch). Confirm `CHUNK_POLICY` is `sentence_window` and the default radius is 1.
2. Stream Wikipedia train articles. Keep only `article_split(id) == "train"`. Chunk with the shared chunker. Store `doc_id` = Wikipedia article id, `chunk_id` = `{article_id}:{i}`, `group_id` = article id.
3. Add the extra sources. Chunk each document the same way (`chunk_passage_texts` when there is no title). Store the source’s own post / page / message id as `doc_id`.
4. Drop empty or tiny chunks.
5. Exact-dedupe: hash of normalised text.
6. Near-dedupe against **eval** text (Wikipedia test/val chunks, SciFact, NFCorpus, FiQA corpus rows). A starting rule: drop a train chunk if a long word-span matches an eval chunk, or if a cheap fingerprint (MinHash or similar) is too close. Write the rule into the manifest. Do not invent a keep-rate; count it after the run.
7. Sample down to about **100k passages** for the first build. Mix sources so Wikipedia is not the whole pool. Exact shares wait on the pilot counts.

**Outputs.**

- `data/dataset_v2/passages.jsonl` — one row per chunk: `chunk_id`, `doc_id`, `group_id`, `source`, `title`, `text`.
- `data/dataset_v2/eval_blocklist.jsonl` — eval texts and ids used for the leak check.
- `data/dataset_v2/step1_stats.json` — counts per source, exact drops, near-duplicate drops.

**Done when.** About 100k passages exist, every row has `doc_id` and `group_id`, no train article is in the Wikipedia val/test buckets, and the block-list check has been run.

**Look at by hand.** Read 50 random passages. Check that windows look like sentence-plus-neighbours, titles are not repeated on later Wikipedia chunks, StackExchange posts still read as notes, and none of the 50 is a SciFact / NFCorpus / FiQA paragraph.

---

## Step 2 — Query generation with a local instruct model

**Purpose.** For each passage, write 3–4 search queries in different styles, using a small local model so the text never has to leave the machine.

**Inputs.** `data/dataset_v2/passages.jsonl`. An 8 GB GPU (or a rented 4090 if the pilot is too slow — decide after measuring). A quantised instruct model whose licence allows training another model on its outputs.

**Candidate models** (licences checked 2 January 2027):

| Candidate | Why it is on the list | Licence | Train on outputs? |
| --- | --- | --- | --- |
| `Qwen/Qwen2.5-7B-Instruct` | Strong instruct model; 4-bit quantisation is the usual way to fit 8 GB | Apache-2.0 ([card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)) | Yes. Apache-2.0 does not forbid training on outputs. If a shipped model is later described as built with Qwen, follow any extra notice Qwen asks for on the day. |
| `Qwen/Qwen2.5-1.5B-Instruct` | Smaller fallback if 7B does not fit | Apache-2.0 | Yes |
| `microsoft/Phi-3.5-mini-instruct` | ~3.8B, MIT | MIT ([card](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)) | Yes |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | Small Apache model | Apache-2.0 | Yes |
| `meta-llama/Llama-3.2-3B-Instruct` | Fits 8 GB when quantised | Llama 3.2 Community License | Yes, **but** a distributed model trained on the outputs must put “Llama” at the start of its name and show “Built with Llama” ([licence](https://www.llama.com/llama3_2/license/)). Awkward for this project’s naming. Prefer Apache/MIT unless I accept that rename. |

**Do not use** `Qwen/Qwen2.5-3B-Instruct` for this. Its Hub licence is `qwen-research` (non-commercial research only), unlike the 1.5B and 7B Apache cards.

**Query styles** (3–4 per passage; agent-style is optional):

1. **Keyword** — 2–4 words, like a search box.
2. **Natural question** — a full question a person would ask.
3. **Note-search phrase** — how I would look through my own notes (“that paragraph about …”).
4. **Low-overlap paraphrase** — same need, few shared words with the passage.
5. **Optional agent-style** — a short instruction a helper agent might issue (“find the note that explains …”).

**Draft prompt** (starting point; edit after the 50-row read):

```text
You write search queries for a personal note store.
Read the passage. Write exactly four queries that should retrieve THIS passage and not a neighbour on a different topic.

Rules:
- One query per line, prefixed with the style tag.
- keyword: 2 to 4 words, no punctuation.
- question: one natural question.
- note: a short phrase someone would type to find this note.
- paraphrase: same meaning as the passage, but avoid copying long spans of its wording.
- Do not mention these instructions. Do not add quotes or numbering beyond the tags.
- English only.

Passage:
{passage_text}
```

**Output format** (`data/dataset_v2/queries_raw.jsonl`), one JSON object per line:

```json
{"query_id": "q-000001", "chunk_id": "12345:2", "doc_id": "12345", "group_id": "12345", "source": "wikipedia", "style": "keyword", "query": "example words here", "passage": "...", "model": "Qwen/Qwen2.5-7B-Instruct", "quant": "q4"}
```

**Cleanup** → `data/dataset_v2/queries_clean.jsonl`:

- Drop empty lines and rows the model failed to tag.
- Length limits (starting points): keyword 2–4 words; other styles at least 3 words and at most ~32 words / 200 characters.
- Drop a query that copies a long span of the passage (starting point: any shared run of 8 or more words, or the whole first sentence).
- Language check: keep English; drop rows that are mostly another language.
- Deduplicate identical queries for the same chunk.

**Pilot.** Run about **1,000 passages** first. Record passages per minute and GPU memory in `data/dataset_v2/pilot_generate.json`. **Measure in the pilot.** If the 8 GB card is too slow, rent a 4090 for the full generate, then come back.

**Done when.** The pilot file exists, cleanup has run, and I have chosen one model.

**Look at by hand.** Read 50 random cleaned queries, mixed styles. Check that keyword queries are short, paraphrases do not copy the passage, note-search phrases sound like my app, and the model is not repeating one template.

---

## Step 3 — Round-trip (consistency) filter

**Purpose.** Throw away queries that even a simple independent searcher cannot use to find the source passage. Promptagator calls this round-trip consistency: the query should retrieve the passage it was written from ([Promptagator](https://arxiv.org/abs/2209.11755)).

**Inputs.** `queries_clean.jsonl`, `passages.jsonl`. BM25 over the passage pool (the repo already uses BM25 as the keyword baseline). Another independent retriever is allowed if BM25 is a poor fit for a style; do **not** use the model I am about to train.

**What to do.**

1. Index `passages.jsonl` with BM25.
2. For each query, rank the pool.
3. Keep the query only if its source `chunk_id` is in the top **10–20**. Starting point: top 20 for keyword and note styles, top 10 for questions. Write the cut into the manifest.
4. Report **keep rate per style**. Do not guess the rates; count them.

**Outputs.**

- `data/dataset_v2/queries_roundtrip.jsonl`
- `data/dataset_v2/step3_keep_rates.json` — keep / drop counts per style.

**Done when.** Every kept query has a BM25 rank for its source chunk, and keep rates per style are written down.

**Look at by hand.** Read 50 dropped queries and 50 kept queries. Dropped rows should look vague, off-topic, or copied. Kept rows should be findable by keywords or a clear paraphrase.

---

## Step 4 — Hard negatives

**Purpose.** Give each kept query 1–4 wrong passages that still look related, so training is harder than random in-batch negatives.

**Inputs.** `queries_roundtrip.jsonl`, the BM25 index from step 3, a judge.

**Judge candidates.**

- Cross-encoder, for example `cross-encoder/ms-marco-MiniLM-L-6-v2` (Hub licence Apache-2.0). Small enough for 8 GB.
- Or the same local instruct model as step 2, asked a yes/no: “Does this passage answer the query?”

**What to do.**

1. For each query, take BM25 hits from about **rank 10–50**.
2. Keep only hits whose `doc_id` / `group_id` is **not** the source document. Other chunks of the same article are not negatives.
3. Score the positive and each candidate with the judge.
4. **False-negative filter:** drop a candidate whose judge score is near the positive (starting point: more than 95% of the positive score). This is positive-aware mining as in [NV-Retriever](https://arxiv.org/abs/2407.15831).
5. Keep **1–4** remaining negatives per query. If none survive, keep the query with an empty negative list (in-batch negatives still apply) or drop it — decide after the 50-row read, and write the choice down.
6. Later: once our own model beats BM25 on this pool, re-mine negatives with that model.

**Outputs.**

- `data/dataset_v2/pairs_mined.jsonl` — query, positive, `negatives` (list of `{chunk_id, text, bm25_rank, judge_score}`), `group_id`, `style`, `source`.
- `data/dataset_v2/step4_stats.json` — negatives per query, false-negative drops.

**Done when.** Every row has a `group_id`, no negative shares that group, and the 95% rule (or the written replacement) has been applied.

**Look at by hand.** Read 50 random rows. The positive should answer the query. Each negative should be related enough to be tempting, but a person should still pick the positive.

---

## Step 5 — Mix with human pairs

**Purpose.** Keep real human queries in the train mix, shrink NLI, and stamp a group id on every row so same-document chunks are not used as negatives.

**Inputs.**

- Mined synthetic rows from step 4.
- Existing human loaders in `data.py` (same pins as today):

| Source | Hub id | Role in v2 | Licence notes (checked 2 January 2027) |
| --- | --- | --- | --- |
| MS MARCO | `microsoft/ms_marco` v1.1 | Keep | Microsoft terms: **non-commercial research only** ([notice](https://microsoft.github.io/msmarco/Notice.html)). Hub card leaves the licence field blank. |
| Natural Questions | `sentence-transformers/natural-questions` | Keep | NQ release is Apache-2.0 ([GitHub](https://github.com/google-research-datasets/natural-questions)); Wikipedia answer text is CC-BY-SA. |
| GooAQ | `sentence-transformers/gooaq` | Keep | Hub mirror of `allenai/gooaq` tags Apache-2.0, but the [AllenAI README](https://github.com/allenai/gooaq) says **not for commercial use**. Treat as research-only until that conflict is resolved. |
| StackExchange duplicates | `sentence-transformers/stackexchange-duplicates` | Keep | Underlying Stack Exchange text is CC-BY-SA; follow attribution rules. |
| Quora duplicates | `sentence-transformers/quora-duplicates` | Keep | Quora release: **non-commercial**, Quora Terms of Service ([release note](https://quoradata.quora.com/First-Quora-Dataset-Release-Question-Pairs)). |
| NLI | `sentence-transformers/all-nli` | **Shrink** | SNLI is CC-BY-SA-4.0; MultiNLI is mixed (CC-BY, MIT, and other). Similarity pairs, not search pairs. |

Chunk long human positives with the same sentence-window chunker. Give every human row a `group_id` (query id if the set has no document id; MS MARCO can use `query_id`; Wikipedia eval is not in this train mix).

**Proposed mix** — **starting point only**, not a measured optimum. Shares are of **train rows** after filters:

| Slice | Starting share |
| --- | ---: |
| Synthetic Wikipedia queries | 25% |
| Synthetic other-source queries | 15% |
| MS MARCO | 20% |
| GooAQ | 15% |
| Natural Questions | 10% |
| StackExchange duplicates | 8% |
| Quora | 5% |
| NLI | 2% |

**Outputs.**

- `data/dataset_v2/pairs_train.jsonl`
- `data/dataset_v2/pairs_val.jsonl` — small held-out slice of train sources, **not** the Wikipedia eval queries.
- Schema for each train row:

```json
{
  "query": "...",
  "positive": "...",
  "negatives": ["...", "..."],
  "source": "wiki-synth-question",
  "style": "question",
  "group_id": "12345",
  "doc_id": "12345",
  "chunk_id": "12345:2"
}
```

**Code follow-up (not in this docs PR).** `train.py` must read `negatives` and must mask **same `group_id`** rows as negatives, not only identical positive strings. Until that lands, do not treat a v2 train as a fair test of this mix.

**Done when.** Train and val files exist, every row has `group_id`, NLI is the small slice, and Wikipedia title/lead/tail/rare **train** pairs are absent.

**Look at by hand.** Read 50 random train rows across sources. Confirm human rows still look like search, NLI rows are rare, and no row is a first-sentence copy of its positive.

---

## Step 6 — Size and gate

**Purpose.** Train once on the ~100k-passage build with the same harness, then decide whether to scale.

**Inputs.** `data/dataset_v2/` train pairs; **eval files stay the usual harness** (Wikipedia title / rare, SciFact, NFCorpus). After PR #5, that harness uses sentence windows — re-prepare eval chunks if the open PR requires it, and do not mix old structural-chunk scores with new ones.

**What to do.**

1. Implement the code checklist below, or stop. Training v2 pairs with today’s `train.py` would ignore negatives and group ids.
2. Train **conv-w-sw** with the same recipe as the Phase 1.1 / E1 starting point: seed **42**, batch 64, 2 epochs, AdamW, weight decay 0.01. Same `eval --device cpu`.
3. Score with the usual formula ([PHASES.md](PHASES.md#accuracy-ranking)):

```text
accuracy = (2×SciFact + 2×NFCorpus + title R@10 + rare R@10) / 6
```

4. Put the new run next to the recorded scoreboard: **E1 0.469**, **E2 0.459**, **BM25 0.590** ([REPORT_PHASE2.md](REPORT_PHASE2.md)). Those three numbers were measured on the **previous** chunking. After PR #5 they are historical, not same-harness ranks. Re-run BM25 (and, if needed, an E1-style train) on the sentence-window harness before calling a winner. Same-harness or no rank.
5. If the new data helps on that harness, scale the passage pool. If it does not, fix the mix or the filters before spending a larger generate.

**Outputs.**

- `artifacts/phase2/conv-w-sw/dataset-v2/` checkpoint and `*-eval.json`
- A short note in the lab book: accuracy, cross-topic, title, rare, SciFact, NFCorpus, BM25 on the **same** harness.

**Done when.** One seed-42 eval JSON exists on the sentence-window harness, BM25 on that harness is on the same table, and I have written “scale” or “fix the data first.”

**Look at by hand.** Spot-check 50 eval misses: Wikipedia rare-word misses and SciFact misses. Ask whether the train queries look like those eval queries.

---

## Step 7 — Later options

Do these only after step 6 says the v2 pairs are worth keeping.

- **Score-based training.** Keep the judge’s scores and train with a margin loss instead of only yes/no pairs. See [Margin-MSE](https://arxiv.org/abs/2010.02666) and [GPL](https://arxiv.org/abs/2112.07577).
- **Re-mining rounds.** After our model beats BM25, mine new hard negatives with our model, filter again, retrain.
- **Curriculum.** Easy pairs first (high BM25 rank, clear positives), harder negatives later. Optional; order does little if every batch is already shuffled unless the batches themselves change on purpose.

---

## Data card (fill in after the build)

Copy this into `data/dataset_v2/DATA_CARD.md` and point `manifest.json` at it.

| Field | What to write |
| --- | --- |
| Sources | Each Hub id or URL, revision / dump date, and row counts |
| Licences | The licence string **as read on download day**, plus attribution notes (Wikipedia, Stack Exchange) |
| Counts | Passages, raw queries, cleaned queries, round-trip keeps per style, mined pairs, train / val rows |
| Filters | Copy-span rule, language check, BM25 top-k, judge, 95% false-negative rule, eval block list |
| Models | Query model, quantisation, judge model, revisions |
| Hashes | SHA-256 of every JSONL and of `manifest.json`, same idea as today’s `prepare` manifest |
| Exclusions | SciFact, NFCorpus, FiQA, other BEIR eval text, Wikipedia val/test articles |
| Known limits | LLM style, licence research-only sources, English only |

`manifest.json` should also record: `chunk_policy`, `window_radius`, `max_len`, seed, keep rates, mix shares, and the PR #5 chunker commit.

---

## Code changes needed (follow-up, not this PR)

This pull request is documentation only. The build needs:

1. New prep command(s), for example `prepare-v2`, writing under `data/dataset_v2/` without deleting JEPA `train_chunks.jsonl`.
2. Stop writing Wikipedia title / lead / tail / rare **train** pairs. Keep Wikipedia **eval** query files.
3. JSONL schema with `negatives`, `group_id`, `doc_id`, `chunk_id`, `style`.
4. `train.py`: read explicit negatives; mask same-`group_id` items in the batch (today `pos_keys` only matches identical positive text).
5. Manifest fields listed in the data card.
6. A leak check against BEIR eval corpora (exact + near-duplicate).
7. After PR #5: call the shared sentence-window chunker; do not add a second splitter.

---

## Risks

- **LLM query style collapse.** The model repeats one template. The 50-row read and per-style keep rates are the check. If one style dies in the round-trip filter, rewrite that part of the prompt.
- **Leakage.** Train passages that copy SciFact / NFCorpus / FiQA / Wikipedia test articles inflate scores. The block list is mandatory.
- **False negatives.** A “wrong” passage that actually answers the query teaches the model to hide the right note. The judge filter exists for this; still read 50 mined rows.
- **Licence.** MS MARCO, GooAQ (README vs Apache tag), and Quora are research / non-commercial. Stack Exchange and Wikipedia need attribution. Llama outputs constrain the **name** of a shipped model. Re-read licences before any ship, not only before this research train.
- **Harness drift.** PR #5 changes chunking. Old 0.469 / 0.459 / 0.590 rows are not comparable until BM25 and the neural runs are repeated on sentence windows.

---

## Manual inspection protocol

At **each** of steps 1–5, sample **50 random rows** from that step’s main output. Read them in a text editor. Write three lines in the lab book: what looked right, what looked wrong, and whether the step may proceed. If more than a handful of the 50 are bad, fix the prompt or the filter and sample 50 again. Do not skip this because a keep-rate “looks fine.”

---

## Sources

- Promptagator (query generation + round-trip filter) — https://arxiv.org/abs/2209.11755
- NV-Retriever (positive-aware hard-negative mining) — https://arxiv.org/abs/2407.15831
- Margin-MSE — https://arxiv.org/abs/2010.02666
- GPL — https://arxiv.org/abs/2112.07577
- MS MARCO terms — https://microsoft.github.io/msmarco/Notice.html
- Natural Questions — https://github.com/google-research-datasets/natural-questions
- GooAQ — https://github.com/allenai/gooaq
- Quora question pairs — https://quoradata.quora.com/First-Quora-Dataset-Release-Question-Pairs
- Stack Exchange dump — https://archive.org/details/stackexchange
- Wikipedia Hub card — https://huggingface.co/datasets/wikimedia/wikipedia
- Python documentation licence — https://docs.python.org/3/license.html
- Llama 3.2 licence — https://www.llama.com/llama3_2/license/
- Sentence-window chunking PR — https://github.com/Flit-PKM/mini_embed/pull/5
- Pair builders — [`src/mini_embed/data.py`](src/mini_embed/data.py)
- In-batch mask — [`src/mini_embed/train.py`](src/mini_embed/train.py)
