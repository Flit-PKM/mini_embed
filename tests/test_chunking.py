from mini_embed.chunking import (
    CHUNK_POLICY,
    WINDOW_RADIUS,
    aggregate_pool_score,
    chunk_note_spans,
    chunk_note_texts,
    compose_note_text,
)
from mini_embed.data import _article_pairs_and_chunks
from mini_embed.pipeline import index_note
from mini_embed.tokenizer import train_bpe

BODY = (
    "The river floods in spring after heavy rain. "
    "Farmers move livestock to higher ground. "
    "The town council opens the old shelter."
)


def _tok(sample: str = BODY):
    return train_bpe([sample] * 20, vocab_size=512)


def test_chunk_policy_constant():
    assert CHUNK_POLICY == "sentence_window"
    assert WINDOW_RADIUS == 1


def test_sentence_windows_include_neighbours():
    tok = _tok()
    body = BODY
    spans = chunk_note_spans("", body, tok, max_len=128, window_radius=1)
    assert len(spans) == 3
    assert "The river floods in spring after heavy rain." in spans[0]["text"]
    assert "Farmers move livestock to higher ground." in spans[0]["text"]
    assert "The town council opens the old shelter." not in spans[0]["text"]
    assert "The river floods in spring after heavy rain." in spans[1]["text"]
    assert "Farmers move livestock to higher ground." in spans[1]["text"]
    assert "The town council opens the old shelter." in spans[1]["text"]
    note = compose_note_text("", body)
    for span in spans:
        assert note[span["start"] : span["end"]] == span["text"]
        assert note[span["centre_start"] : span["centre_end"]]
        assert span["centre_start"] >= span["start"]
        assert span["centre_end"] <= span["end"]
    assert (
        note[spans[1]["centre_start"] : spans[1]["centre_end"]]
        == "Farmers move livestock to higher ground."
    )


def test_title_only_on_first_window():
    tok = _tok("River notes " + BODY)
    title, body = "River notes", BODY
    spans = chunk_note_spans(title, body, tok, max_len=128)
    assert len(spans) > 1
    assert spans[0]["text"].startswith("River notes")
    assert spans[0]["start"] == 0
    for span in spans[1:]:
        assert "River notes" not in span["text"]


def test_single_sentence_and_title_only_yield_one_chunk():
    tok = _tok("Zebras Zebras are African equines.")
    title, body = "Zebras", "Zebras are African equines."
    spans = chunk_note_spans(title, body, tok, max_len=64)
    assert len(spans) == 1
    assert spans[0]["text"] == compose_note_text(title, body)
    title_only = chunk_note_spans("Only title", "", tok, max_len=64)
    assert len(title_only) == 1
    assert title_only[0]["text"] == "Only title"


def test_short_fragment_merges_into_neighbour():
    sample = "Keep this longer sentence. See above. Next longer sentence."
    tok = train_bpe([sample] * 8, vocab_size=512)
    body = "Keep this longer sentence. See above. Next longer sentence."
    spans = chunk_note_spans("", body, tok, max_len=128)
    centres = [
        body[span["centre_start"] : span["centre_end"]]
        if span["centre_start"] < len(body)
        else span["text"]
        for span in spans
    ]
    # Body-only compose is the body itself.
    centres = [
        compose_note_text("", body)[span["centre_start"] : span["centre_end"]] for span in spans
    ]
    assert all(centre.strip() != "See above." for centre in centres)
    assert any("See above." in centre for centre in centres)


def test_trim_drops_far_neighbour_then_shaves_outer_edge():
    left = "Previous neighbour sentence has many extra words here."
    centre = "Centre sentence stays."
    right = "Next neighbour sentence also has many extra words here."
    body = f"{left} {centre} {right}"
    tok = train_bpe([body] * 8, vocab_size=512)
    full = chunk_note_spans("", body, tok, max_len=128, window_radius=1)
    mid = next(span for span in full if "Centre sentence stays." in span["text"])
    assert left in mid["text"] and right in mid["text"]

    tight = chunk_note_spans("", body, tok, max_len=18, window_radius=1)
    mid_tight = next(span for span in tight if "Centre sentence stays." in span["text"])
    assert not (left in mid_tight["text"] and right in mid_tight["text"])
    encoded = tok.encode(mid_tight["text"])
    assert len(encoded) <= 18


def test_oversized_centre_is_bisected():
    tok = train_bpe(["word"] * 4, vocab_size=512)
    body = "word " * 80
    spans = chunk_note_spans("Title", body, tok, max_len=16)
    assert len(spans) > 1
    assert "Title" in spans[0]["text"]
    assert "Title" not in spans[1]["text"]
    for span in spans:
        assert len(tok.encode(span["text"])) <= 16 or len(tok.encode(span["text"])) <= 17


def test_structural_policy_still_selectable():
    tok = train_bpe(["word hello"], vocab_size=512)
    long_body = "word " * 80
    texts = chunk_note_texts(
        "Title", long_body, tok, max_len=16, overlap=4, policy="structural"
    )
    assert len(texts) > 1
    assert "Title" in texts[0]
    assert "Title" not in texts[1]


def test_dataprep_and_serving_chunks_match():
    title = "Rareium Notes"
    body = (
        "Rareium Notes is a long enough article body. "
        "The second sentence continues the topic. "
        "A third sentence adds more detail for the window. "
        "See above. "
        "The last sentence wraps the note."
    )
    # dataprep skips articles shorter than 200 chars
    body = body + (" Extra padding sentence for length." * 4)
    tok = train_bpe([title, body, compose_note_text(title, body)] * 4, vocab_size=512)
    serving = chunk_note_spans(title, body, tok, max_len=64)
    dataprep = chunk_note_texts(title, body, tok, max_len=64)
    assert [span["text"] for span in serving] == dataprep

    record = _article_pairs_and_chunks(
        tok, {"id": "rare-1", "title": title, "text": body}, max_len=64
    )
    assert record is not None
    _split, _pairs, chunks = record
    assert [chunk["text"] for chunk in chunks] == dataprep


def test_index_note_uses_same_spans_as_chunker():
    class _Tok:
        def __init__(self, inner):
            self.inner = inner

        def encode(self, text, max_len=None):
            return self.inner.encode(text, max_len=max_len)

        def token_byte_spans(self, text):
            return self.inner.token_byte_spans(text)

    class _Embedder:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer
            self.max_len = 64
            self.asymmetric = False
            self.dim = 2
            self.meta = {"model_id": "toy"}

        def encode(self, texts, role="doc"):
            import numpy as np

            return np.ones((len(texts), 2), dtype="float32")

    title, body = "Note title", BODY
    tok = train_bpe([title, body] * 4, vocab_size=512)
    embedder = _Embedder(tok)
    from pathlib import Path

    out = index_note(embedder, Path("."), title, body)
    spans = chunk_note_spans(title, body, tok, max_len=64)
    assert [chunk["text"] for chunk in out["chunks"]] == [span["text"] for span in spans]
    assert [chunk["centre_start"] for chunk in out["chunks"]] == [
        span["centre_start"] for span in spans
    ]


def test_pool_score_max_and_top2_mean():
    assert aggregate_pool_score([0.2, 0.9, 0.4]) == 0.9
    assert abs(aggregate_pool_score([0.2, 0.9, 0.4], "top2_mean") - 0.65) < 1e-9
    assert aggregate_pool_score([0.5], "top2_mean") == 0.5
