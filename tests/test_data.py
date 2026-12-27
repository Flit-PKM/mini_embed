import random

from mini_embed.data import (
    _article_pairs_and_chunks,
    article_split,
    cap_pairs,
    cap_wiki_articles,
    rare_train_pairs,
    source_counts,
    split_supervised,
    title_token_counts,
    wiki_eval_rows,
)
from mini_embed.tokenizer import train_bpe


def test_article_split_is_stable():
    assert article_split("123") == article_split("123")
    splits = {article_split(str(i)) for i in range(200)}
    assert splits <= {"train", "val", "test"}


def test_cap_and_stratified_supervised_split():
    rng = random.Random(0)
    wiki = [{"query": f"q{i}", "positive": f"p{i}", "source": "wikipedia-title"} for i in range(10)]
    assert len(cap_pairs(wiki, 4, rng)) == 4
    wiki_articles = []
    for i in range(6):
        wiki_articles.extend(
            [
                {
                    "query": f"t{i}",
                    "positive": f"p{i}",
                    "source": "wikipedia-title",
                    "article": str(i),
                },
                {
                    "query": f"l{i}",
                    "positive": f"p{i}",
                    "source": "wikipedia-lead",
                    "article": str(i),
                },
            ]
        )
    capped = cap_wiki_articles(wiki_articles, 5, random.Random(0))
    kept = {row["article"] for row in capped}
    assert kept
    for article in kept:
        sources = {row["source"] for row in capped if row["article"] == article}
        assert sources == {"wikipedia-title", "wikipedia-lead"}

    rows = []
    for source in ("msmarco", "quora"):
        for i in range(20):
            rows.append({"query": f"{source}-{i}", "positive": "p", "source": source})
    train, val = split_supervised(rows, random.Random(1), val_frac=0.05)
    assert source_counts(val) == {"msmarco": 1, "quora": 1}
    assert source_counts(train) == {"msmarco": 19, "quora": 19}


def test_wiki_eval_rows_include_lead_and_rare_tokens():
    chunks = [
        {"id": "a:0", "article": "a", "title": "Rareium Notes", "text": "lead text"},
        {"id": "b:0", "article": "b", "title": "Common Notes", "text": "other"},
    ]
    pairs = [
        {
            "query": "Rareium Notes",
            "positive": "lead text",
            "source": "wikipedia-title",
            "article": "a",
        },
        {
            "query": "A lead sentence about rareium.",
            "positive": "lead text",
            "source": "wikipedia-lead",
            "article": "a",
        },
        {"query": "Common Notes", "positive": "other", "source": "wikipedia-title", "article": "b"},
        {"query": "Common Notes", "positive": "x", "source": "wikipedia-title", "article": "train"},
    ]
    train_titles = [
        {"query": "Common Notes", "source": "wikipedia-title"},
        {"query": "Common Notes", "source": "wikipedia-title"},
        {"query": "Common Notes", "source": "wikipedia-title"},
        {"query": "Rareium Notes", "source": "wikipedia-title"},
    ]
    rows = wiki_eval_rows(chunks, pairs, title_token_counts(train_titles), rare_max=2)
    kinds = {(row["kind"], row["query"]) for row in rows}
    assert ("title", "Rareium Notes") in kinds
    assert ("lead", "A lead sentence about rareium.") in kinds
    assert ("rare", "Rareium") in kinds
    assert ("rare", "Common") not in kinds
    rare_pairs = rare_train_pairs(pairs, title_token_counts(train_titles), rare_max=2)
    assert rare_pairs == [
        {
            "query": "Rareium",
            "positive": "lead text",
            "source": "wikipedia-rare",
            "article": "a",
        }
    ]


def test_train_articles_skip_chunk_materialization():
    tok = train_bpe(["Rareium Notes lead text " * 20], vocab_size=320)
    row = {
        "id": "0",
        "title": "Rareium Notes",
        "text": "Rareium Notes is a long enough article body. " * 20,
    }
    # Force a train bucket if needed by scanning ids; split is hashed.
    record = _article_pairs_and_chunks(tok, row)
    assert record is not None
    split, pairs, chunks = record
    assert pairs
    assert all(pair["source"] != "wikipedia-view" for pair in pairs)
    if split == "train":
        assert chunks == []
    else:
        assert chunks
