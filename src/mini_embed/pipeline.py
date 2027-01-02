"""Production index-note / embed-query responses (dense, L2-normalized)."""

from __future__ import annotations

from pathlib import Path

from mini_embed.bundle import public_model_id
from mini_embed.chunking import chunk_note_spans
from mini_embed.infer import Embedder


def _envelope(embedder: Embedder, model_dir: Path) -> dict:
    return {
        "model_id": public_model_id(embedder.meta, model_dir),
        "dimension": int(embedder.dim),
        "metric": "cosine",
        "normalized": True,
    }


def _doc_role(embedder: Embedder) -> str:
    return "doc" if embedder.asymmetric else "query"


def index_note(
    embedder: Embedder,
    model_dir: Path,
    title: str,
    body: str,
) -> dict:
    spans = chunk_note_spans(
        title,
        body,
        embedder.tokenizer,
        max_len=embedder.max_len,
    )
    if not spans:
        return {**_envelope(embedder, model_dir), "chunks": []}
    texts = [span["text"] for span in spans]
    vectors = embedder.encode(texts, role=_doc_role(embedder))
    chunks = []
    for ordinal, (span, vec) in enumerate(zip(spans, vectors, strict=True)):
        chunks.append(
            {
                "ordinal": ordinal,
                "text": span["text"],
                "start": span["start"],
                "end": span["end"],
                "centre_start": span["centre_start"],
                "centre_end": span["centre_end"],
                "embedding": [float(x) for x in vec.tolist()],
            }
        )
    return {**_envelope(embedder, model_dir), "chunks": chunks}


def embed_query(embedder: Embedder, model_dir: Path, text: str) -> dict:
    vec = embedder.encode([text], role="query")[0]
    return {
        **_envelope(embedder, model_dir),
        "embedding": [float(x) for x in vec.tolist()],
    }