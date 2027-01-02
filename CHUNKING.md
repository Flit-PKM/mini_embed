# Chunking policy

One policy everywhere: **sentence windows** (`CHUNK_POLICY` in `chunking.py`). Data prep, JEPA train chunks, supervised pair expansion, eval, and `index-note` all call the same function with the same settings.

The older **structural** packer is still available with `--chunk-policy structural` so you can compare. New runs default to sentence windows.

## How a note is cut

- Title and body are joined as `title`, a blank line, then `body`. If only one of them is present, that text is used alone.
- The body is split into sentences at paragraph breaks, then at `.` `!` `?`.
- Each sentence becomes the **centre** of its own chunk. The chunk text is that sentence plus the neighbour sentences around it. The default radius is 1: previous sentence + centre + next sentence. Change the radius with `--window-radius`.
- Very short leftovers (under 5 tokens, for example `See above.`) are not their own centre. They are folded into the neighbouring sentence, preferring the sentence before them.
- A chunk may not exceed `max_len` tokens (128 on the usual `data/` setup). If the window is too long, the far neighbour is dropped first. If it is still too long, the remaining neighbour is trimmed from its outer edge. Only after that is an oversized centre sentence split in half, the same way the old code split long sentences.
- The title is kept on the **first window only**. Later windows are body-only. That matches the old rule: a title query still has a first chunk that contains the title, and later chunks stay focused on the body. There was no reason in the code to repeat the title on every window.
- A note that is only a title, or whose body is a single sentence, still yields one chunk.
- Serving returns two character ranges: `start`/`end` for the whole window, and `centre_start`/`centre_end` for the centre sentence, so the app can highlight the exact sentence.

## Data prep is the same rule

`prepare` does not use a second splitter. Wikipedia articles go through the same `chunk_note_texts` path as `index-note`. JEPA reads those Wikipedia chunks from `train_chunks.jsonl`. Supervised positives are expanded with `chunk_passage_texts`, which is the same chunker with an empty title. Eval rebuilds BEIR documents with `chunks_for_document`, which again calls the same function.

When several chunks belong to one note or document, the note score is the **best chunk score**. `--pool-score top2_mean` averages the top two chunk scores instead. Wikipedia eval still reports both per-chunk hits and article-pooled hits; BEIR eval pools by parent document id.

Manifest and eval harness record `chunk_policy`, `window_radius`, `chunk_overlap` (used only by structural), `max_len`, and `beir_index`.

## Old data is not comparable

Existing `data/` dirs, checkpoints, and indexes were built with structural chunks. Re-run `prepare`, retrain, and rebuild indexes before comparing numbers. After re-prepare, delete stale `data/*/eval_tokens/` and `data/bm25_beir_*.json` so eval rebuilds caches.

## Structural (optional)

`--chunk-policy structural` packs as many whole sentences as fit in `max_len`, overlaps 32 tokens, and still puts the title only on chunk 0.
