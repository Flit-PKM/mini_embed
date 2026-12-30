import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mini_embed.config import ModelConfig
from mini_embed.eval import (
    bm25_beir,
    eval_latency,
    load_or_bm25_beir,
    load_or_tokenize,
    run_eval,
    truncate_text,
)
from mini_embed.infer import Embedder, Index
from mini_embed.tokenizer import train_bpe
from mini_embed.train import save_untrained


def _toy_eval_data(tmp: Path) -> Path:
    texts = [f"topic {i} uniquephrase{i} document" for i in range(8)]
    tok = train_bpe(texts, vocab_size=512)
    tok.save(tmp / "tokenizer.json")
    chunks = [
        {"id": f"{i}:0", "article": str(i), "text": texts[i], "title": f"topic {i}"}
        for i in range(8)
    ]
    with (tmp / "test_chunks.jsonl").open("w", encoding="utf-8") as fh:
        for row in chunks:
            fh.write(json.dumps(row) + "\n")
    queries = [
        {
            "query": "topic 0 uniquephrase0",
            "article": "0",
            "relevant_ids": ["0:0"],
            "kind": "title",
        },
        {
            "query": "topic 3 uniquephrase3",
            "article": "3",
            "relevant_ids": ["3:0"],
            "kind": "lead",
        },
        {"query": "uniquephrase0", "article": "0", "relevant_ids": ["0:0"], "kind": "rare"},
    ]
    with (tmp / "wiki_eval.jsonl").open("w", encoding="utf-8") as fh:
        for row in queries:
            fh.write(json.dumps(row) + "\n")
    with (tmp / "pairs_val.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(4):
            fh.write(json.dumps({"query": texts[i], "positive": texts[i]}) + "\n")
    return tmp


def _tiny_ckpt(data_dir: Path, out_dir: Path) -> Path:
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=32)
    return save_untrained(data_dir, out_dir, cfg=cfg)


def test_encode_ids_matches_encode(tmp_path: Path):
    data_dir = _toy_eval_data(tmp_path / "data")
    ckpt = _tiny_ckpt(data_dir, tmp_path / "ckpt")
    embedder = Embedder.load(ckpt, device="cpu")
    texts = ["topic 0 uniquephrase0", "topic 1 uniquephrase1"]
    ids = [embedder.tokenizer.encode(t, max_len=embedder.max_len) for t in texts]
    np.testing.assert_allclose(embedder.encode(texts), embedder.encode_ids(ids), atol=1e-6)
    chunks = [{"id": "0", "text": texts[0]}, {"id": "1", "text": texts[1]}]
    a = Index.build(embedder, chunks)
    b = Index.build(embedder, chunks, ids=ids)
    np.testing.assert_allclose(a.vectors, b.vectors, atol=1e-6)


def test_token_cache_roundtrip(tmp_path: Path):
    data_dir = _toy_eval_data(tmp_path / "data")
    ckpt = _tiny_ckpt(data_dir, tmp_path / "ckpt")
    embedder = Embedder.load(ckpt, device="cpu")
    texts = ["topic 0 uniquephrase0", "hello cache"]
    cache_path = tmp_path / "eval_tokens" / "wiki_chunks.json"
    first = load_or_tokenize(embedder, texts, cache_path, "hash-a")
    assert cache_path.exists()
    calls = {"n": 0}
    original = embedder.tokenizer.encode

    def counted(text, max_len=None):
        calls["n"] += 1
        return original(text, max_len=max_len)

    embedder.tokenizer.encode = counted  # type: ignore[method-assign]
    second = load_or_tokenize(embedder, texts, cache_path, "hash-a")
    assert second == first
    assert calls["n"] == 0
    third = load_or_tokenize(embedder, texts, cache_path, "hash-b")
    assert third == first
    assert calls["n"] == len(texts)


def test_latency_stays_on_cpu(tmp_path: Path):
    data_dir = _toy_eval_data(tmp_path / "data")
    ckpt = _tiny_ckpt(data_dir, tmp_path / "ckpt")
    cpu = Embedder.load(ckpt, device="cpu")
    stats = eval_latency(cpu, ["topic 0 uniquephrase0"], warmup=1)
    assert stats["n"] == 1
    if torch.cuda.is_available():
        gpu = Embedder.load(ckpt, device="cuda")
        with pytest.raises(ValueError, match="CPU"):
            eval_latency(gpu, ["topic 0 uniquephrase0"], warmup=0)
        report = run_eval(
            ckpt,
            data_dir,
            out_path=tmp_path / "eval.json",
            device="cuda",
        )
        assert report["encode_device"] == "cuda"
        assert "p50_ms" in report["latency"]
        assert (tmp_path / "eval.index" / "vectors.npy").exists()
        assert report["wikipedia"]["index_path"] == str(tmp_path / "eval.index")
        cache = data_dir / "eval_tokens" / cpu.tokenizer.fingerprint() / "wiki_chunks.json"
        assert cache.exists()
        assert "ship_bytes" in report["model_bytes"]
        assert "search_p50_ms" in report["latency"]
        assert "bm25" in report["wikipedia"]
        assert "article_pool" in report["wikipedia"]
        assert "first_chunk" in report["wikipedia"]
        assert report["harness"]["max_len"] == cpu.max_len
    else:
        report = run_eval(ckpt, data_dir, out_path=tmp_path / "eval.json", device="cpu")
        assert report["encode_device"] == "cpu"
        assert (tmp_path / "eval.index").exists()
        assert "ship_bytes" in report["model_bytes"]
        assert "search_p50_ms" in report["latency"]
        assert "bm25" in report["wikipedia"]
        assert report["harness"]["data_dir"] == str(data_dir)
        assert report["harness"]["max_len"] == cpu.max_len


def test_eval_report_experiment_keys(tmp_path: Path):
    data_dir = _toy_eval_data(tmp_path / "data")
    with (data_dir / "test_chunks.jsonl").open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh if line.strip()]
    with (data_dir / "test_chunks.jsonl").open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            chunk["article"] = chunk["id"]
            fh.write(json.dumps(chunk) + "\n")
    ckpt = _tiny_ckpt(data_dir, tmp_path / "ckpt")
    report = run_eval(
        ckpt,
        data_dir,
        out_path=tmp_path / "eval-exp.json",
        device="cpu",
        article_pool=True,
        dims=[16, 32],
    )
    assert "ship_bytes" in report["model_bytes"]
    assert "16" in report["wikipedia_dims"]
    assert "32" in report["wikipedia_dims"]
    assert report["wikipedia"]["title"]["n"] == 1
    assert "article_pool" in report["wikipedia"]
    assert "first_chunk" in report["wikipedia"]
    assert "rare_slices" in report["wikipedia"]


def _toy_beir():
    docs = [
        {"id": "a", "text": "alpha document about cats"},
        {"id": "b", "text": "beta document about dogs"},
        {"id": "c", "text": "unrelated weather report"},
    ]
    queries = [{"_id": "q1", "text": "alpha cats"}]
    qrels = {"q1": {"a": 1}}
    tok = train_bpe([doc["text"] for doc in docs] + ["alpha cats"], vocab_size=512)
    return docs, queries, qrels, tok


def test_bm25_beir_ranks_matching_document():
    docs, queries, qrels, tok = _toy_beir()
    result = bm25_beir(docs, queries, qrels, tok, max_len=32, k=10)
    assert result["n"] == 1
    assert result["recall@10"] == 1.0
    assert result["mrr@10"] == 1.0
    assert result["ndcg@10"] == 1.0
    assert result["max_len"] == 32
    assert result["tokenizer"] == tok.fingerprint()


def test_bm25_beir_truncation_drops_late_cue():
    filler = " ".join(["pad"] * 40)
    docs = [
        {"id": "hit", "text": f"{filler} latecue"},
        {"id": "early", "text": "latecue appears in this short document"},
    ]
    queries = [{"_id": "q1", "text": "latecue"}]
    qrels = {"q1": {"hit": 1}}
    tok = train_bpe([docs[0]["text"], docs[1]["text"], "latecue"], vocab_size=512)
    truncated = truncate_text(tok, docs[0]["text"], 8)
    assert "latecue" not in truncated.lower()
    assert "latecue" in truncate_text(tok, docs[1]["text"], 8).lower()
    full = bm25_beir(docs, queries, qrels, tok, max_len=256, k=2)
    cut = bm25_beir(docs, queries, qrels, tok, max_len=8, k=1)
    assert full["recall@2"] == 1.0
    assert cut["recall@1"] == 0.0


def test_bm25_beir_cache_respects_tokenizer_and_max_len(tmp_path: Path, monkeypatch):
    docs, queries, qrels, tok = _toy_beir()
    first = load_or_bm25_beir(tmp_path, "toy", docs, queries, qrels, tok, 32, k=10)
    cache_path = tmp_path / "bm25_beir_toy.json"
    assert cache_path.exists()

    def boom(*_args, **_kwargs):
        raise AssertionError("bm25_beir should not recompute on cache hit")

    monkeypatch.setattr("mini_embed.eval.bm25_beir", boom)
    second = load_or_bm25_beir(tmp_path, "toy", docs, queries, qrels, tok, 32, k=10)
    assert second == first

    monkeypatch.undo()
    shorter = load_or_bm25_beir(tmp_path, "toy", docs, queries, qrels, tok, 8, k=10)
    assert shorter["max_len"] == 8
    other = train_bpe(["different tokenizer sample text"], vocab_size=512)
    changed = load_or_bm25_beir(tmp_path, "toy", docs, queries, qrels, other, 32, k=10)
    assert changed["tokenizer"] == other.fingerprint()
    assert changed["tokenizer"] != first["tokenizer"]
