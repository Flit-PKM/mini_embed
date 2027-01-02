# Chunking policy

One policy everywhere: **structural** (`CHUNK_POLICY` in `chunking.py`). Used by `index-note`, Wikipedia `prepare`, eval chunks, JEPA `train_chunks.jsonl`, supervised pair expansion, and **BEIR** eval (chunked corpus with max-score document pooling).

## Rules

- Composed text: `title\n\nbody` when both are set; otherwise title or body alone.
- **Title only on chunk 0** — later chunks are body-only; overlap never re-includes the title.
- Pack **whole sentences** when they fit in `max_len` tokens (paragraph breaks, then `.!?` boundaries).
- Sentences longer than `max_len` are **bisected by token count** until each piece fits.
- **Overlap** between consecutive chunks: `NOTE_CHUNK_OVERLAP` (32) tokens by default.
- Wikipedia / dataprep: chunk 0 includes `title\n\n` plus initial body; title/lead/rare/tail pairs use matching chunk texts; rare positives pick the chunk that contains the rare token when possible.
- Supervised pairs: positives longer than `max_len` are split into one pair per `chunk_passage_texts` piece.
- BEIR: each corpus row is chunked like a note (`title` + `text`); dense and BM25 search pool chunk scores by parent doc id.

Manifest and eval harness: `chunk_policy`, `chunk_overlap`, `max_len`, `beir_index=structural_chunks`.

Dataset v2 train pairs assume the sentence-window chunker from [PR #5](https://github.com/Flit-PKM/mini_embed/pull/5), not this structural packer. See [DATASET_V2.md](DATASET_V2.md).

## Legacy benchmarks

Phase 1 / older `data/` dirs (sliding windows, truncated BEIR docs) are not comparable. Re-`prepare`, clear `data/*/eval_tokens/` and `bm25_beir_*.json`, retrain, and re-eval for a new baseline.

## Future options (not implemented)

| Idea | Tradeoff |
|------|----------|
| Recursive separators (`\n\n` → `\n` → `. ` → space) | Better lists/markdown |
| Markdown/code fences as atomic spans | Notes with pasted code |
| Soft boundary in last ~10% of window | Cheaper than full sentence pass |
| Semantic splits (embedding drops) | Extra forward passes |
| Late chunking / multi-vector docs | Model or serving change |