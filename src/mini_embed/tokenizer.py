from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from mini_embed.config import PAD_ID, VOCAB_SIZE
from mini_embed.log import get_logger

log = get_logger("tokenizer")

# PAD=0, bytes 1..256, merges from 257.
BYTE_OFFSET = 1
N_BYTES = 256
FIRST_MERGE_ID = BYTE_OFFSET + N_BYTES
PRETOK = re.compile(r"\s*\S+|\s+")


class ByteBPE:
    def __init__(self, merges: list[tuple[int, int]], vocab_size: int = VOCAB_SIZE):
        self.merges = merges
        self.vocab_size = vocab_size
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.pad_id = PAD_ID
        self._piece_cache: dict[bytes, list[int]] = {}
        self._token_bytes_table = self._build_token_bytes_table()

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        ids: list[int] = []
        for piece in PRETOK.findall(text):
            ids.extend(self._encode_piece(piece.encode("utf-8")))
            if max_len is not None and len(ids) >= max_len:
                return ids[:max_len]
        if not ids:
            ids = [BYTE_OFFSET]  # empty -> NUL byte token, never PAD-only
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def token_byte_spans(self, text: str) -> list[tuple[int, int]]:
        """Byte [start, end) in `text.encode("utf-8")` for each id from `encode(text)`."""
        spans: list[tuple[int, int]] = []
        byte_pos = 0
        table = self._token_bytes_table
        for piece in PRETOK.findall(text):
            for token in self._encode_piece(piece.encode("utf-8")):
                n = len(table[token])
                spans.append((byte_pos, byte_pos + n))
                byte_pos += n
        return spans

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        table = self._token_bytes_table
        n = len(table)
        for token in ids:
            if token == PAD_ID:
                continue
            if 0 <= token < n:
                raw.extend(table[token])
        return raw.decode("utf-8", errors="replace")

    def _encode_piece(self, data: bytes) -> list[int]:
        cached = self._piece_cache.get(data)
        if cached is not None:
            return cached
        tokens = [b + BYTE_OFFSET for b in data]
        if len(tokens) >= 2:
            while True:
                best_rank = None
                best_i = None
                for i in range(len(tokens) - 1):
                    rank = self.ranks.get((tokens[i], tokens[i + 1]))
                    if rank is None:
                        continue
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_i = i
                if best_i is None:
                    break
                merged = FIRST_MERGE_ID + best_rank
                tokens = tokens[:best_i] + [merged] + tokens[best_i + 2 :]
        self._piece_cache[data] = tokens
        return tokens

    def _build_token_bytes_table(self) -> list[bytes]:
        table = [b""] * max(self.vocab_size, FIRST_MERGE_ID + len(self.merges))
        for token in range(BYTE_OFFSET, FIRST_MERGE_ID):
            table[token] = bytes([token - BYTE_OFFSET])
        for i, (left, right) in enumerate(self.merges):
            table[FIRST_MERGE_ID + i] = table[left] + table[right]
        return table

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "merges": self.merges,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ByteBPE:
        payload = json.loads(path.read_text(encoding="utf-8"))
        merges = [tuple(pair) for pair in payload["merges"]]
        return cls(merges, vocab_size=int(payload["vocab_size"]))

    def fingerprint(self) -> str:
        blob = json.dumps({"vocab_size": self.vocab_size, "merges": self.merges}).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _pair_counts(vocab: dict[tuple[int, ...], int]) -> Counter:
    pair_counts: Counter[tuple[int, int]] = Counter()
    for tokens, freq in vocab.items():
        if len(tokens) < 2:
            continue
        for j in range(len(tokens) - 1):
            pair_counts[(tokens[j], tokens[j + 1])] += freq
    return pair_counts


def _best_pair(pair_counts: dict[tuple[int, int], int]) -> tuple[tuple[int, int], int]:
    # Highest count, then smallest pair. Independent of Counter insertion order.
    pair = min(pair_counts, key=lambda item: (-pair_counts[item], item[0], item[1]))
    return pair, pair_counts[pair]


def _merge_token_tuple(
    tokens: tuple[int, ...], pair: tuple[int, int], new_id: int
) -> tuple[int, ...]:
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i < n - 1 and tokens[i] == a and tokens[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return tuple(out)


def _bump_pair(
    pair_counts: dict[tuple[int, int], int],
    heap: list[tuple[int, int, int]],
    pair: tuple[int, int],
    delta: int,
) -> None:
    new = pair_counts.get(pair, 0) + delta
    if new <= 0:
        pair_counts.pop(pair, None)
        return
    pair_counts[pair] = new
    heapq.heappush(heap, (-new, pair[0], pair[1]))


def _add_word_pairs(
    pair_counts: dict[tuple[int, int], int],
    heap: list[tuple[int, int, int]],
    tokens: tuple[int, ...],
    freq: int,
) -> None:
    for j in range(len(tokens) - 1):
        _bump_pair(pair_counts, heap, (tokens[j], tokens[j + 1]), freq)


def _sub_word_pairs(
    pair_counts: dict[tuple[int, int], int],
    heap: list[tuple[int, int, int]],
    tokens: tuple[int, ...],
    freq: int,
) -> None:
    for j in range(len(tokens) - 1):
        _bump_pair(pair_counts, heap, (tokens[j], tokens[j + 1]), -freq)


def _index_word(
    index: dict[tuple[int, int], set[tuple[int, ...]]], tokens: tuple[int, ...]
) -> None:
    for j in range(len(tokens) - 1):
        index[(tokens[j], tokens[j + 1])].add(tokens)


def _unindex_word(
    index: dict[tuple[int, int], set[tuple[int, ...]]], tokens: tuple[int, ...]
) -> None:
    for j in range(len(tokens) - 1):
        pair = (tokens[j], tokens[j + 1])
        bucket = index.get(pair)
        if bucket is None:
            continue
        bucket.discard(tokens)
        if not bucket:
            del index[pair]


def _pop_best(
    heap: list[tuple[int, int, int]], pair_counts: dict[tuple[int, int], int]
) -> tuple[tuple[int, int], int] | None:
    while heap:
        neg, a, b = heapq.heappop(heap)
        count = pair_counts.get((a, b), 0)
        if count == -neg and count > 0:
            return (a, b), count
    return None


def train_bpe(texts: list[str], vocab_size: int = VOCAB_SIZE) -> ByteBPE:
    if vocab_size < FIRST_MERGE_ID:
        raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID}")
    word_freq: Counter[tuple[int, ...]] = Counter()
    for text in texts:
        for piece in PRETOK.findall(text):
            tokens = tuple(b + BYTE_OFFSET for b in piece.encode("utf-8"))
            if tokens:
                word_freq[tokens] += 1

    merges: list[tuple[int, int]] = []
    n_merges = vocab_size - FIRST_MERGE_ID
    vocab = dict(word_freq)
    pair_counts: dict[tuple[int, int], int] = dict(_pair_counts(vocab))
    heap: list[tuple[int, int, int]] = [(-count, a, b) for (a, b), count in pair_counts.items()]
    heapq.heapify(heap)
    index: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
    for tokens in vocab:
        _index_word(index, tokens)
    log.info("bpe start texts=%s unique_pieces=%s merges=%s", len(texts), len(vocab), n_merges)

    for i in range(n_merges):
        picked = _pop_best(heap, pair_counts)
        if picked is None:
            log.warning("bpe stopped early at merge %s; no pairs left", i)
            break
        pair, count = picked
        new_id = FIRST_MERGE_ID + len(merges)
        merges.append(pair)
        affected = list(index.get(pair, ()))
        for tokens in affected:
            freq = vocab.pop(tokens)
            _sub_word_pairs(pair_counts, heap, tokens, freq)
            _unindex_word(index, tokens)
            merged = _merge_token_tuple(tokens, pair, new_id)
            if merged in vocab:
                vocab[merged] += freq
                _add_word_pairs(pair_counts, heap, merged, freq)
            else:
                vocab[merged] = freq
                _add_word_pairs(pair_counts, heap, merged, freq)
                _index_word(index, merged)
        index.pop(pair, None)
        if (i + 1) % 512 == 0 or i + 1 == n_merges:
            log.info("bpe merge %s/%s count=%s", i + 1, n_merges, count)

    log.info("bpe done merges=%s vocab=%s", len(merges), FIRST_MERGE_ID + len(merges))
    return ByteBPE(merges, vocab_size=vocab_size)


def pad_batch(seqs: list[list[int]], pad_id: int = PAD_ID, max_len: int | None = None):
    length = max((len(s) for s in seqs), default=1)
    if max_len is not None:
        length = min(max(length, 1), max_len)
    ids = []
    mask = []
    for seq in seqs:
        clipped = seq[:length]
        pad_n = length - len(clipped)
        ids.append(clipped + [pad_id] * pad_n)
        mask.append([1] * len(clipped) + [0] * pad_n)
    return ids, mask
