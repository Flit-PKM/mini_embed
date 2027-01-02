from mini_embed.chunking import CHUNK_POLICY, chunk_note_texts, compose_note_text
from mini_embed.tokenizer import train_bpe


def test_chunk_policy_constant():
    assert CHUNK_POLICY == "structural"


def test_chunk_note_title_only_on_first_chunk():
    tok = train_bpe(["word hello"], vocab_size=512)
    long_body = "word " * 80
    texts = chunk_note_texts("Title", long_body, tok, max_len=16, overlap=4)
    assert len(texts) > 1
    assert "Title" in texts[0]
    assert "Title" not in texts[1]


def test_wikipedia_style_chunk_zero_includes_title():
    tok = train_bpe(["Article body text."], vocab_size=512)
    title, body = "Zebras", "Zebras are African equines."
    lead = chunk_note_texts(title, body, tok, max_len=64)[0]
    assert lead == compose_note_text(title, body)