"""Sentence-aware chunking for index-note, dataprep, JEPA, and eval."""

from __future__ import annotations

import bisect
import re

from mini_embed.tokenizer import ByteBPE

CHUNK_POLICY = "sentence_window"
CHUNK_POLICIES = ("sentence_window", "structural")
NOTE_CHUNK_OVERLAP = 32
WINDOW_RADIUS = 1
MIN_CENTRE_TOKENS = 5
POOL_SCORE = "max"
POOL_SCORES = ("max", "top2_mean")

_SENT_END = re.compile(r"(?<=[.!?])(?:\s+|\n+|$)")


def configure_chunking(
    policy: str | None = None,
    window_radius: int | None = None,
    overlap: int | None = None,
) -> None:
    """Set process-wide defaults used when callers omit policy/radius/overlap."""
    global CHUNK_POLICY, WINDOW_RADIUS, NOTE_CHUNK_OVERLAP
    if policy is not None:
        if policy not in CHUNK_POLICIES:
            raise ValueError(f"chunk policy must be one of {CHUNK_POLICIES}")
        CHUNK_POLICY = policy
    if window_radius is not None:
        if window_radius < 0:
            raise ValueError("window_radius must be >= 0")
        WINDOW_RADIUS = int(window_radius)
    if overlap is not None:
        if overlap < 0:
            raise ValueError("overlap must be >= 0")
        NOTE_CHUNK_OVERLAP = int(overlap)


def chunk_settings() -> dict:
    return {
        "chunk_policy": CHUNK_POLICY,
        "window_radius": WINDOW_RADIUS,
        "chunk_overlap": NOTE_CHUNK_OVERLAP,
        "min_centre_tokens": MIN_CENTRE_TOKENS,
        "pool_score": POOL_SCORE,
    }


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


def _merge_short_sentences(
    sentences: list[tuple[int, int]],
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    min_tokens: int,
) -> list[tuple[int, int]]:
    """Fold fragments under min_tokens into a neighbour so they are not their own centre."""
    if len(sentences) <= 1:
        return list(sentences)
    merged = list(sentences)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_merged: list[tuple[int, int]] = []
        i = 0
        while i < len(merged):
            lo, hi = merged[i]
            if _token_count(starts, byte_spans, lo, hi) >= min_tokens:
                next_merged.append((lo, hi))
                i += 1
                continue
            if next_merged:
                prev_lo, _prev_hi = next_merged[-1]
                next_merged[-1] = (prev_lo, hi)
                changed = True
                i += 1
                continue
            if i + 1 < len(merged):
                _nlo, nhi = merged[i + 1]
                next_merged.append((lo, nhi))
                changed = True
                i += 2
                continue
            next_merged.append((lo, hi))
            i += 1
        merged = next_merged
    return merged


def _char_after_tokens(
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    char_start: int,
    char_end: int,
    keep_tokens: int,
    from_right: bool,
) -> int:
    """Move an outer edge inward so the span keeps `keep_tokens` tokens."""
    tok_start, tok_end = _char_span_token_bounds(starts, byte_spans, char_start, char_end)
    n = tok_end - tok_start
    if keep_tokens >= n:
        return char_end if from_right else char_start
    if keep_tokens <= 0:
        return char_start if from_right else char_end
    if from_right:
        new_end_tok = tok_start + keep_tokens
        if new_end_tok >= len(byte_spans):
            return char_end
        byte_pos = byte_spans[new_end_tok - 1][1]
        return max(char_start + 1, min(_byte_to_char(starts, byte_pos) + 1, char_end))
    new_start_tok = tok_end - keep_tokens
    byte_pos = byte_spans[new_start_tok][0]
    return max(char_start, min(_byte_to_char(starts, byte_pos), char_end - 1))


def _fit_sentence_window(
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    centre_start: int,
    centre_end: int,
    max_len: int,
    left_neighbours: list[tuple[int, int]],
    right_neighbours: list[tuple[int, int]],
    lock_start: int,
) -> tuple[int, int]:
    """Trim neighbours to max_len: drop the far side, then shave the outer edge.

    `lock_start` is the leftmost character that must stay (0 when the title is on
    this window). Title is never treated as a neighbour.
    """
    left = list(left_neighbours)
    right = list(right_neighbours)

    def _bounds() -> tuple[int, int]:
        start = left[0][0] if left else centre_start
        end = right[-1][1] if right else centre_end
        return min(start, lock_start) if lock_start < centre_start else start, end

    win_start, win_end = _bounds()
    if lock_start < win_start:
        win_start = lock_start

    while _token_count(starts, byte_spans, win_start, win_end) > max_len and (
        len(left) + len(right) > 1
    ):
        drop_left = False
        if left and right:
            if len(left) > len(right):
                drop_left = True
            elif len(right) > len(left):
                drop_left = False
            else:
                left_tok = _token_count(starts, byte_spans, left[0][0], centre_start)
                right_tok = _token_count(starts, byte_spans, centre_end, right[-1][1])
                drop_left = left_tok > right_tok
        elif left:
            drop_left = True
        if drop_left:
            left.pop(0)
        else:
            right.pop()
        win_start, win_end = _bounds()
        if lock_start < win_start:
            win_start = lock_start

    if _token_count(starts, byte_spans, win_start, win_end) <= max_len:
        return win_start, win_end

    if left:
        neighbour_lo, neighbour_hi = left[0][0], centre_start
        # Title (if locked) stays; budget is whatever remains after centre+title.
        prefix = _token_count(starts, byte_spans, lock_start, neighbour_lo)
        centre_tokens = _token_count(starts, byte_spans, centre_start, centre_end)
        title_tokens = prefix if lock_start < centre_start else 0
        budget = max(max_len - centre_tokens - title_tokens, 0)
        if budget <= 0:
            left.clear()
        else:
            new_lo = _char_after_tokens(
                starts,
                byte_spans,
                neighbour_lo,
                neighbour_hi,
                keep_tokens=budget,
                from_right=False,
            )
            left[0] = (new_lo, neighbour_hi)
        win_start, win_end = _bounds()
        if lock_start < win_start:
            win_start = lock_start

    if _token_count(starts, byte_spans, win_start, win_end) <= max_len:
        return win_start, win_end

    if right:
        neighbour_lo, neighbour_hi = centre_end, right[-1][1]
        centre_tokens = _token_count(starts, byte_spans, win_start, centre_end)
        budget = max(max_len - centre_tokens, 0)
        if budget <= 0:
            right.clear()
        else:
            new_hi = _char_after_tokens(
                starts,
                byte_spans,
                neighbour_lo,
                neighbour_hi,
                keep_tokens=budget,
                from_right=True,
            )
            right[-1] = (neighbour_lo, new_hi)
        win_start, win_end = _bounds()
        if lock_start < win_start:
            win_start = lock_start

    if _token_count(starts, byte_spans, win_start, win_end) > max_len:
        # Drop any leftover neighbour crumbs so the centre can be bisected.
        left.clear()
        right.clear()
        win_start, win_end = _bounds()
        if lock_start < win_start:
            win_start = lock_start
    return win_start, win_end


def _emit_chunk(
    text: str,
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    start: int,
    end: int,
    centre_start: int,
    centre_end: int,
) -> dict | None:
    if start >= end:
        return None
    chunk_text = text[start:end]
    if not chunk_text.strip():
        return None
    tok_start, tok_end = _char_span_token_bounds(starts, byte_spans, start, end)
    if tok_end <= tok_start:
        return None
    centre_start = max(start, min(centre_start, end))
    centre_end = max(centre_start, min(centre_end, end))
    return {
        "text": chunk_text,
        "start": start,
        "end": end,
        "centre_start": centre_start,
        "centre_end": centre_end,
    }


def _sentence_window_chunks(
    text: str,
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    body_start: int,
    max_len: int,
    window_radius: int,
) -> list[dict]:
    text_end = len(text)
    raw = _split_sentences_in_range(text, body_start, text_end) if body_start < text_end else []
    sentences = _merge_short_sentences(raw, starts, byte_spans, MIN_CENTRE_TOKENS)

    if not sentences:
        if _token_count(starts, byte_spans, 0, text_end) <= max_len:
            chunk = _emit_chunk(text, starts, byte_spans, 0, text_end, 0, text_end)
            return [chunk] if chunk else []
        chunks = []
        for i, (lo, hi) in enumerate(
            _split_oversized_span(text, starts, byte_spans, 0, text_end, max_len)
        ):
            chunk = _emit_chunk(text, starts, byte_spans, lo if i else 0, hi, lo, hi)
            if chunk:
                chunks.append(chunk)
        return chunks

    chunks: list[dict] = []
    n = len(sentences)
    for i, (centre_start, centre_end) in enumerate(sentences):
        left_i = max(0, i - window_radius)
        right_i = min(n - 1, i + window_radius)
        left_neighbours = sentences[left_i:i]
        right_neighbours = sentences[i + 1 : right_i + 1]
        lock_start = 0 if i == 0 and body_start > 0 else centre_start
        win_start, win_end = _fit_sentence_window(
            starts,
            byte_spans,
            centre_start,
            centre_end,
            max_len,
            left_neighbours,
            right_neighbours,
            lock_start,
        )
        if _token_count(starts, byte_spans, win_start, win_end) <= max_len:
            chunk = _emit_chunk(
                text, starts, byte_spans, win_start, win_end, centre_start, centre_end
            )
            if chunk:
                chunks.append(chunk)
            continue

        # Neighbours are gone; bisect an oversized centre (title stays on the first piece).
        split_lo = 0 if i == 0 and body_start > 0 else centre_start
        split_hi = centre_end
        pieces = _split_oversized_span(text, starts, byte_spans, split_lo, split_hi, max_len)
        for p_i, (plo, phi) in enumerate(pieces):
            piece_start = 0 if i == 0 and p_i == 0 and body_start > 0 else plo
            chunk = _emit_chunk(
                text,
                starts,
                byte_spans,
                piece_start,
                phi,
                max(plo, centre_start),
                min(phi, centre_end),
            )
            if chunk:
                chunks.append(chunk)
    return chunks


def _structural_chunks(
    text: str,
    starts: list[int],
    byte_spans: list[tuple[int, int]],
    body_start: int,
    max_len: int,
    overlap: int,
) -> list[dict]:
    if _token_count(starts, byte_spans, 0, len(text)) <= max_len:
        chunk = _emit_chunk(text, starts, byte_spans, 0, len(text), 0, len(text))
        return [chunk] if chunk else []

    chunks = []
    for char_start, char_end in _structural_char_ranges(
        text, starts, byte_spans, body_start, max_len=max_len, overlap=overlap
    ):
        chunk = _emit_chunk(
            text, starts, byte_spans, char_start, char_end, char_start, char_end
        )
        if chunk:
            chunks.append(chunk)
    return chunks


def chunk_note_spans(
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int | None = None,
    policy: str | None = None,
    window_radius: int | None = None,
) -> list[dict]:
    """Chunks over title+body with 0-based [start, end) into that string.

    Default policy is sentence_window: one window per sentence, plus neighbours.
    structural packs whole sentences into max_len with token overlap.
    Title is included only in the first window/chunk.
    """
    policy = CHUNK_POLICY if policy is None else policy
    overlap = NOTE_CHUNK_OVERLAP if overlap is None else overlap
    window_radius = WINDOW_RADIUS if window_radius is None else window_radius
    if policy not in CHUNK_POLICIES:
        raise ValueError(f"chunk policy must be one of {CHUNK_POLICIES}")

    text = compose_note_text(title, body)
    if not text:
        return []
    ids = tokenizer.encode(text)
    byte_spans = tokenizer.token_byte_spans(text)
    if len(byte_spans) != len(ids):
        raise RuntimeError("tokenizer byte spans do not match encode() length")
    starts = _char_byte_starts(text)
    body_start = body_start_char(title, body)

    if policy == "structural":
        return _structural_chunks(text, starts, byte_spans, body_start, max_len, overlap)
    return _sentence_window_chunks(
        text, starts, byte_spans, body_start, max_len, window_radius
    )


def chunk_note_texts(
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int | None = None,
    policy: str | None = None,
    window_radius: int | None = None,
) -> list[str]:
    """Split title+body into chunk strings (dataprep + index-note)."""
    return [
        c["text"]
        for c in chunk_note_spans(
            title,
            body,
            tokenizer,
            max_len,
            overlap=overlap,
            policy=policy,
            window_radius=window_radius,
        )
    ]


def chunk_passage_texts(
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int | None = None,
    policy: str | None = None,
    window_radius: int | None = None,
) -> list[str]:
    """Passage-only chunks (supervised positives with no title)."""
    return chunk_note_texts(
        "",
        body,
        tokenizer,
        max_len,
        overlap=overlap,
        policy=policy,
        window_radius=window_radius,
    )


def chunks_for_document(
    doc_id: str,
    title: str,
    body: str,
    tokenizer: ByteBPE,
    max_len: int,
    overlap: int | None = None,
    policy: str | None = None,
    window_radius: int | None = None,
) -> list[dict]:
    """Chunks for one corpus row (`article` = parent doc id for pooling)."""
    title = (title or "").strip()
    body = (body or "").strip()
    kwargs = {
        "max_len": max_len,
        "overlap": overlap,
        "policy": policy,
        "window_radius": window_radius,
    }
    if title:
        texts = chunk_note_texts(title, body, tokenizer, **kwargs)
    elif body:
        texts = chunk_passage_texts(body, tokenizer, **kwargs)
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


def aggregate_pool_score(scores: list[float], mode: str | None = None) -> float:
    """Score a note from its chunk scores: max, or mean of the top two."""
    mode = POOL_SCORE if mode is None else mode
    if mode not in POOL_SCORES:
        raise ValueError(f"pool score must be one of {POOL_SCORES}")
    if not scores:
        return float("-inf")
    if mode == "top2_mean":
        top = sorted(scores, reverse=True)[:2]
        return float(sum(top) / len(top))
    return float(max(scores))
