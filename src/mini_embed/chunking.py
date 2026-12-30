"""Note chunking for production index-note (wiki-style token windows)."""

from __future__ import annotations

from mini_embed.data import chunk_token_ids
from mini_embed.tokenizer import ByteBPE

NOTE_CHUNK_OVERLAP = 32


def compose_note_text(title: str, body: str) -> str:
    title = (title or "").strip()
    body = (body or "").strip()
    if title and body:
        return f"{title}\n\n{body}"
    return title or body


def chunk_note_texts(
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int = NOTE_CHUNK_OVERLAP,
) -> list[str]:
    """Split title+body into decoded token windows (same policy as Wikipedia eval chunks)."""
    text = compose_note_text(title, body)
    if not text:
        return []
    ids = tokenizer.encode(text)
    windows = chunk_token_ids(ids, max_len=max_len, overlap=overlap)
    return [tokenizer.decode(window) for window in windows]