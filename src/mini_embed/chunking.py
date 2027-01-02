"""Sentence-aware chunking for index-note, dataprep, JEPA, and eval."""

from __future__ import annotations

import bisect
import re

from mini_embed.tokenizer import ByteBPE

CHUNK_POLICY = "structural"
NOTE_CHUNK_OVERLAP = 32

_SENT_END = re.compile(r"(?<=[.!?])(?:\s+|\n+|$)")


def compose_note_text(title: str, body: str) -> str:
    title = (title or "").strip()
    body = (body or "").strip()
    if title and body:
        return f"{title}\n\n{body}"
    return title or body


def body_start_char(title: str, body: str) -> int:
    """Character offset where body begins inside compose_note_text (title only on chunk 0)."""
    title = (title or "").strip()
    body = (body or "").strip()
    if title and body:
        return len(title) + 2
    return 0


def _char_byte_starts(text: str) -> list[int]:
    starts = [0]
    n = 0
    for ch in text:
        n += len(ch.encode("utf-8"))
        starts.append(n)
    return starts


def _char_span_token_bounds(
    starts: list[int], byte_spans: list[tuple[int, int]], char_start: int, char_end: int
) -> tuple[int, int]:
    if char_start >= char_end:
        return 0, 0
    start_byte = starts[char_start]
    end_byte = starts[char_end]
    tok_starts = [span[0] for span in byte_spans]
    tok_start = bisect.bisect_right(tok_starts, start_byte) - 1
    tok_start = max(0, min(tok_start, len(byte_spans)))
    tok_end = bisect.bisect_left([span[1] for span in byte_spans], end_byte)
    tok_end = max(tok_start, min(tok_end, len(byte_spans)))
    return tok_start, tok_end


def _token_count(
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    char_start: int,
    char_end: int,
) -> int:
    tok_start, tok_end = _char_span_token_bounds(starts, byte_spans, char_start, char_end)
    return tok_end - tok_start


def _byte_to_char(starts: list[int], byte_pos: int) -> int:
    return bisect.bisect_right(starts, byte_pos) - 1


def _append_stripped_span(
    text: str, spans: list[tuple[int, int]], abs_lo: int, abs_hi: int
) -> None:
    raw = text[abs_lo:abs_hi]
    stripped = raw.strip()
    if not stripped:
        return
    lead = raw.find(stripped)
    spans.append((abs_lo + lead, abs_lo + lead + len(stripped)))


def _split_sentences_in_range(text: str, char_lo: int, char_hi: int) -> list[tuple[int, int]]:
    """Best-effort sentence spans [start, end) for text[char_lo:char_hi]."""
    if char_lo >= char_hi:
        return []
    spans: list[tuple[int, int]] = []
    cursor = char_lo
    while cursor < char_hi:
        para_break = text.find("\n\n", cursor, char_hi)
        para_end = para_break if para_break >= 0 else char_hi
        para = text[cursor:para_end]
        local = 0
        matched = False
        for match in _SENT_END.finditer(para):
            matched = True
            end_local = match.end()
            if end_local > local:
                _append_stripped_span(text, spans, cursor + local, cursor + end_local)
            local = end_local
        if local < len(para):
            _append_stripped_span(text, spans, cursor + local, cursor + para_end)
        elif not matched and para:
            _append_stripped_span(text, spans, cursor, para_end)
        if para_break < 0:
            break
        cursor = para_end + 2
    if spans:
        return spans
    _append_stripped_span(text, spans, char_lo, char_hi)
    return spans


def _split_oversized_span(
    text: str,
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    char_start: int,
    char_end: int,
    max_tokens: int,
) -> list[tuple[int, int]]:
    """Recursively bisect token ranges until each piece fits max_tokens."""
    if _token_count(starts, byte_spans, char_start, char_end) <= max_tokens:
        return [(char_start, char_end)]
    tok_start, tok_end = _char_span_token_bounds(starts, byte_spans, char_start, char_end)
    if tok_end - tok_start <= 1:
        return [(char_start, char_end)]
    mid_tok = tok_start + (tok_end - tok_start) // 2
    mid_byte = byte_spans[mid_tok][0]
    mid_char = _byte_to_char(starts, mid_byte)
    mid_char = max(char_start + 1, min(mid_char, char_end - 1))
    left = _split_oversized_span(text, starts, byte_spans, char_start, mid_char, max_tokens)
    right = _split_oversized_span(text, starts, byte_spans, mid_char, char_end, max_tokens)
    return left + right


def _body_segments(
    text: str,
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    body_start: int,
    text_end: int,
    max_len: int,
) -> list[tuple[int, int]]:
    if body_start >= text_end:
        return []
    raw_sents = _split_sentences_in_range(text, body_start, text_end)
    segments: list[tuple[int, int]] = []
    for char_start, char_end in raw_sents:
        segments.extend(
            _split_oversized_span(text, starts, byte_spans, char_start, char_end, max_len)
        )
    return segments


def _overlap_char_start(
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    prev_char_end: int,
    body_start: int,
    overlap: int,
) -> int:
    _, tok_end = _char_span_token_bounds(starts, byte_spans, 0, prev_char_end)
    tok_begin = max(0, tok_end - overlap)
    byte_pos = byte_spans[tok_begin][0]
    char_pos = _byte_to_char(starts, byte_pos)
    if body_start > 0:
        return max(char_pos, body_start)
    return char_pos


def _structural_char_ranges(
    text: str,
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    body_start: int,
    max_len: int,
    overlap: int,
) -> list[tuple[int, int]]:
    text_end = len(text)
    segments = _body_segments(text, starts, byte_spans, body_start, text_end, max_len)

    if body_start > 0 and not segments:
        # Title-only tail is empty; still embed title once.
        return [(0, text_end)] if _token_count(starts, byte_spans, 0, text_end) else []

    if not segments and body_start == 0:
        if _token_count(starts, byte_spans, 0, text_end) <= max_len:
            return [(0, text_end)]
        return _split_oversized_span(text, starts, byte_spans, 0, text_end, max_len)

    chunks: list[tuple[int, int]] = []
    seg_idx = 0
    char_start = 0

    while True:
        if char_start == 0 and body_start > 0:
            chunk_end = body_start
            while seg_idx < len(segments):
                next_end = segments[seg_idx][1]
                if _token_count(starts, byte_spans, 0, next_end) > max_len:
                    break
                chunk_end = next_end
                seg_idx += 1
            if chunk_end <= body_start and seg_idx < len(segments):
                chunk_end = segments[seg_idx][1]
                seg_idx += 1
            chunks.append((0, chunk_end))
            if chunk_end >= text_end:
                break
            char_start = _overlap_char_start(starts, byte_spans, chunk_end, body_start, overlap)
            if char_start >= text_end:
                break
            continue

        chunk_end = char_start
        if seg_idx < len(segments):
            while seg_idx < len(segments):
                seg_lo, seg_hi = segments[seg_idx]
                if seg_hi <= char_start:
                    seg_idx += 1
                    continue
                candidate_end = seg_hi
                if _token_count(starts, byte_spans, char_start, candidate_end) > max_len:
                    break
                chunk_end = candidate_end
                seg_idx += 1
        if chunk_end <= char_start:
            if seg_idx >= len(segments):
                break
            seg_lo, seg_hi = segments[seg_idx]
            forced_end = max(seg_hi, seg_lo + 1)
            forced_end = min(forced_end, text_end)
            chunk_end = forced_end
            seg_idx += 1
        chunks.append((char_start, chunk_end))
        if chunk_end >= text_end:
            break
        next_start = _overlap_char_start(starts, byte_spans, chunk_end, body_start, overlap)
        if next_start <= char_start:
            next_start = min(char_start + 1, text_end)
        char_start = next_start
        while seg_idx < len(segments) and segments[seg_idx][1] <= char_start:
            seg_idx += 1

    if chunks and chunks[-1][1] < text_end:
        tail_start = _overlap_char_start(starts, byte_spans, chunks[-1][1], body_start, overlap)
        if tail_start < text_end and tail_start > chunks[-1][0]:
            chunks.append((tail_start, text_end))
        else:
            chunks[-1] = (chunks[-1][0], text_end)
    return chunks


def chunk_note_spans(
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int = NOTE_CHUNK_OVERLAP,
) -> list[dict]:
    """Sentence-aware chunks over title+body with 0-based [start, end) into that string.

    Title is included only in chunk 0; later chunks overlap by `overlap` tokens in the body.
    """
    text = compose_note_text(title, body)
    if not text:
        return []
    ids = tokenizer.encode(text)
    byte_spans = tokenizer.token_byte_spans(text)
    if len(byte_spans) != len(ids):
        raise RuntimeError("tokenizer byte spans do not match encode() length")
    starts = _char_byte_starts(text)
    body_start = body_start_char(title, body)

    if _token_count(starts, byte_spans, 0, len(text)) <= max_len:
        return [{"text": text, "start": 0, "end": len(text)}]

    char_ranges = _structural_char_ranges(
        text, starts, byte_spans, body_start, max_len=max_len, overlap=overlap
    )
    chunks = []
    for char_start, char_end in char_ranges:
        if char_start >= char_end:
            continue
        chunk_text = text[char_start:char_end]
        if not chunk_text.strip() and chunks:
            continue
        tok_start, tok_end = _char_span_token_bounds(starts, byte_spans, char_start, char_end)
        if tok_end <= tok_start:
            continue
        chunks.append(
            {
                "text": chunk_text,
                "start": char_start,
                "end": char_end,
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
    """Split title+body into chunk strings (dataprep + index-note)."""
    return [c["text"] for c in chunk_note_spans(title, body, tokenizer, max_len, overlap)]


def chunk_passage_texts(
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int = NOTE_CHUNK_OVERLAP,
) -> list[str]:
    """Passage-only chunks (supervised positives with no title)."""
    return chunk_note_texts("", body, tokenizer, max_len, overlap)


def chunks_for_document(
    doc_id: str,
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int = NOTE_CHUNK_OVERLAP,
) -> list[dict]:
    """Structural chunks for one corpus row (`article` = parent doc id for pooling)."""
    title = (title or "").strip()
    body = (body or "").strip()
    if title:
        texts = chunk_note_texts(title, body, tokenizer, max_len, overlap)
    elif body:
        texts = chunk_passage_texts(body, tokenizer, max_len, overlap)
    else:
        return []
    return [
        {"id": f"{doc_id}:{i}", "article": doc_id, "text": text}
        for i, text in enumerate(texts)
    ]


def first_sentence(body: str, max_chars: int = 400) -> str:
    """First sentence-like span for synthetic queries (dataprep)."""
    body = (body or "").strip()
    if not body:
        return ""
    spans = _split_sentences_in_range(body, 0, len(body))
    if not spans:
        return body[:max_chars]
    start, end = spans[0]
    return body[start:end][:max_chars]