from collections import Counter

from mini_embed.tokenizer import (
    BYTE_OFFSET,
    FIRST_MERGE_ID,
    PRETOK,
    ByteBPE,
    _best_pair,
    _merge_token_tuple,
    _pair_counts,
    pad_batch,
    train_bpe,
)


def _train_bpe_recount(texts: list[str], vocab_size: int) -> list[tuple[int, int]]:
    word_freq: Counter[tuple[int, ...]] = Counter()
    for text in texts:
        for piece in PRETOK.findall(text):
            tokens = tuple(b + BYTE_OFFSET for b in piece.encode("utf-8"))
            if tokens:
                word_freq[tokens] += 1
    vocab = dict(word_freq)
    merges: list[tuple[int, int]] = []
    for _ in range(vocab_size - FIRST_MERGE_ID):
        pair_counts = _pair_counts(vocab)
        if not pair_counts:
            break
        pair, _count = _best_pair(pair_counts)
        new_id = FIRST_MERGE_ID + len(merges)
        merges.append(pair)
        merged_vocab: dict[tuple[int, ...], int] = {}
        for tokens, freq in vocab.items():
            key = _merge_token_tuple(tokens, pair, new_id)
            merged_vocab[key] = merged_vocab.get(key, 0) + freq
        vocab = merged_vocab
    return merges


def test_token_byte_spans_cover_utf8():
    tok = train_bpe(["café naïve 😀", "hello world"], vocab_size=300)
    text = "café 😀\n\nnaïve"
    ids = tok.encode(text)
    spans = tok.token_byte_spans(text)
    raw = text.encode("utf-8")
    assert len(spans) == len(ids)
    rebuilt = bytearray()
    table = tok._token_bytes_table
    for token, (a, b) in zip(ids, spans, strict=True):
        piece = table[token]
        assert raw[a:b] == piece
        rebuilt.extend(piece)
    assert bytes(rebuilt) == raw


def test_roundtrip_ascii_punct_unicode():
    tok = train_bpe(
        [
            "Hello, world!",
            "path/to/file.py",
            "cafe naive",
            "unicode: café — 東京",
        ],
        vocab_size=512,
    )
    for text in ["Hello, world!", "path/to/file.py", "café", "東京 notes"]:
        ids = tok.encode(text)
        assert ids
        assert 0 not in ids
        decoded = tok.decode(ids)
        assert decoded == text
        assert tok.encode(text) == ids


def test_incremental_bpe_matches_recount():
    texts = [
        "Hello, world!",
        "unicode: café",
        "the quick brown fox " * 5,
        "hello hello hello",
    ]
    for vocab_size in (320, 400, 512):
        fast = train_bpe(texts, vocab_size=vocab_size)
        naive = _train_bpe_recount(texts, vocab_size=vocab_size)
        assert fast.merges == naive


def test_train_bpe_deterministic():
    texts = ["hello world", "hello again", "path/to/file.py"]
    a = train_bpe(texts, vocab_size=400)
    b = train_bpe(texts, vocab_size=400)
    assert a.merges == b.merges
    assert a.fingerprint() == b.fingerprint()


def test_max_len_and_padding():
    tok = ByteBPE(merges=[], vocab_size=512)
    ids = tok.encode("abcdef", max_len=3)
    assert len(ids) == 3
    padded, mask = pad_batch([ids, tok.encode("z")], max_len=8)
    assert len(padded[0]) == len(padded[1])
    assert mask[1][-1] == 0
