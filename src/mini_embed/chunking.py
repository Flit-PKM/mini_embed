"""Note chunking for production index-note (wiki-style token windows)."""

from __future__ import annotations

import bisect

from mini_embed.config import MAX_LEN
from mini_embed.tokenizer import ByteBPE

NOTE_CHUNK_OVERLAP = 32


def chunk_token_ranges(
    n: int, max_len: int = MAX_LEN, overlap: int = 32
) -> list[tuple[int, int]]:
    if n <= 0:
        return []
    if n <= max_len:
        return [(0, n)]
    step = max(max_len - overlap, 1)
    ranges = []
    for start in range(0, n, step):
        end = min(start + max_len, n)
        if end > start:
            ranges.append((start, end))
        if start + max_len >= n:
            break
    return ranges


def compose_note_text(title: str, body: str) -> str:
    title = (title or "").strip()
    body = (body or "").strip()
    if title and body:
        return f"{title}\n\n{body}"
    return title or body


def _char_byte_starts(text: str) -> list[int]:
    starts = [0]
    n = 0
    for ch in text:
        n += len(ch.encode("utf-8"))
        starts.append(n)
    return starts


def _char_span(starts: list[int], start_byte: int, end_byte: int) -> tuple[int, int]:
    """Map a UTF-8 byte span onto character offsets, covering any split code point."""
    n_chars = len(starts) - 1
    if start_byte >= starts[-1]:
        start_char = n_chars
    else:
        start_char = bisect.bisect_right(starts, start_byte) - 1
    end_char = bisect.bisect_left(starts, end_byte)
    return start_char, end_char


def chunk_note_spans(
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int = NOTE_CHUNK_OVERLAP,
) -> list[dict]:
    """Token windows over title+body with 0-based [start, end) offsets into that string."""
    text = compose_note_text(title, body)
    if not text:
        return []
    ids = tokenizer.encode(text)
    byte_spans = tokenizer.token_byte_spans(text)
    if len(byte_spans) != len(ids):
        raise RuntimeError("tokenizer byte spans do not match encode() length")
    starts = _char_byte_starts(text)
    chunks = []
    for tok_start, tok_end in chunk_token_ranges(len(ids), max_len=max_len, overlap=overlap):
        start_byte = byte_spans[tok_start][0]
        end_byte = byte_spans[tok_end - 1][1]
        start, end = _char_span(starts, start_byte, end_byte)
        chunks.append(
            {
                "text": tokenizer.decode(ids[tok_start:tok_end]),
                "start": start,
                "end": end,
            }
        )
    return chunks


def chunk_note_texts(
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int = NOTE_CHUNK_OVERLAP,
) -> list[str]:
    """Split title+body into decoded token windows (same policy as Wikipedia eval chunks)."""
    return [c["text"] for c in chunk_note_spans(title, body, tokenizer, max_len, overlap)]
