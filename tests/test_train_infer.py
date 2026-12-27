import json
from pathlib import Path

import pytest
import torch

from mini_embed.checkpoint import load_model
from mini_embed.config import ModelConfig
from mini_embed.infer import Embedder, Index
from mini_embed.tokenizer import train_bpe
from mini_embed.train import info_nce, train


def _write_toy_data(tmp: Path) -> None:
    texts = []
    rows = []
    for i in range(32):
        query = f"topic {i} uniquephrase{i}"
        positive = f"document about topic {i} uniquephrase{i} details"
        rows.append({"query": query, "positive": positive, "source": "toy"})
        texts.extend([query, positive])
    tok = train_bpe(texts, vocab_size=512)
    tok.save(tmp / "tokenizer.json")
    with (tmp / "pairs_train.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    with (tmp / "pairs_val.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def test_tiny_overfit_and_search(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_toy_data(data_dir)
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = train(
        data_dir=data_dir,
        out_dir=tmp_path / "run",
        stage="float",
        epochs=1,
        batch_size=16,
        lr=3e-3,
        max_steps=80,
        device=device,
        cfg=cfg,
    )
    model, tokenizer, meta = load_model(ckpt, device="cpu")
    embedder = Embedder(model, tokenizer, meta, device="cpu")
    chunks = []
    rows = []
    with (data_dir / "pairs_train.jsonl").open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            row = json.loads(line)
            rows.append(row)
            chunks.append({"id": str(i), "text": row["positive"], "title": row["query"]})
    index = Index.build(embedder, chunks)
    hits = index.search_text(embedder, rows[0]["query"], k=5)
    assert hits
    assert hits[0]["id"] == "0" or any(h["id"] == "0" for h in hits)
    vec = embedder.encode([rows[0]["query"]])
    assert vec.shape == (1, 32)
    assert abs(float((vec[0] ** 2).sum()) - 1.0) < 1e-4

    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    train(
        data_dir=data_dir,
        out_dir=tmp_path / "queue",
        stage="float",
        epochs=1,
        batch_size=8,
        lr=3e-3,
        max_steps=4,
        device="cpu",
        cfg=cfg,
        optimizer="adamw",
        weight_decay=0.01,
        queue_size=16,
        extra_pairs=extra,
    )
    for dtype in ("int8", "binary"):
        compressed = Index.build(embedder, chunks, index_dtype=dtype, binary_rescore=True)
        hits = compressed.search_text(embedder, rows[0]["query"], k=5)
        assert hits
        compressed.save(tmp_path / f"index-{dtype}")
        loaded = Index.load(tmp_path / f"index-{dtype}")
        assert loaded.search_text(embedder, rows[0]["query"], k=3)


def test_info_nce_masks_duplicate_positives():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    d = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    keys = torch.tensor([0, 0, 1])
    masked = info_nce(q, d, temperature=0.05, pos_keys=keys)
    plain = info_nce(q, d, temperature=0.05)
    assert torch.isfinite(masked)
    assert masked < plain


def test_init_rejects_architecture_mismatch(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_toy_data(data_dir)
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=1, n_heads=4, ffn_dim=64, max_len=32)
    ckpt = train(
        data_dir=data_dir,
        out_dir=tmp_path / "run",
        stage="float",
        max_steps=2,
        batch_size=8,
        device="cpu",
        cfg=cfg,
    )
    other = ModelConfig(
        vocab_size=512, dim=32, n_layers=1, n_heads=4, ffn_dim=64, max_len=32, mixer="hash"
    )
    with pytest.raises(ValueError, match="architecture mismatch"):
        train(
            data_dir=data_dir,
            out_dir=tmp_path / "mismatch",
            stage="float",
            init=ckpt,
            max_steps=1,
            device="cpu",
            cfg=other,
        )
