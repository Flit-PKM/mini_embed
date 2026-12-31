"""JEPA pretrain utilities and checkpoint contract."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from mini_embed.checkpoint import load_model
from mini_embed.config import ModelConfig
from mini_embed.model import build_model
from mini_embed.pretrain import (
    JEPAModule,
    apply_span_mask_embeds,
    collate_jepa,
    jepa_cosine_loss,
    pool_span_mean,
    smoke_pretrain,
)
from mini_embed.tokenizer import pad_batch, train_bpe
from mini_embed.train import _assert_init_compatible


def _write_jepa_toy_data(tmp: Path, max_len: int = 32) -> None:
    texts: list[str] = []
    rows = []
    chunks = []
    for i in range(32):
        query = f"topic {i} uniquephrase{i}"
        positive = f"document about topic {i} uniquephrase{i} details " * 4
        rows.append({"query": query, "positive": positive, "source": "toy"})
        chunks.append({"id": f"a{i}:0", "article": f"a{i}", "title": f"T{i}", "text": positive})
        texts.extend([query, positive])
    tok = train_bpe(texts, vocab_size=512)
    tok.save(tmp / "tokenizer.json")
    with (tmp / "pairs_train.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    with (tmp / "pairs_val.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    with (tmp / "train_chunks.jsonl").open("w", encoding="utf-8") as fh:
        for row in chunks:
            fh.write(json.dumps(row) + "\n")
    (tmp / "manifest.json").write_text(json.dumps({"max_len": max_len}), encoding="utf-8")


def test_mask_skips_pad_positions():
    embeds = torch.randn(2, 8, 4)
    pad_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0]])
    mask_vec = torch.tensor([1.0, 0.0, -1.0, 0.5])
    start = torch.tensor([1, 0])
    end = torch.tensor([5, 4])
    out = apply_span_mask_embeds(embeds, pad_mask, start, end, mask_vec)
    assert torch.allclose(out[0, 5:], embeds[0, 5:])
    assert torch.allclose(out[0, 2], mask_vec)
    assert torch.allclose(out[1, 3], mask_vec)
    assert torch.allclose(out[1, 4:], embeds[1, 4:])


def test_jepa_forward_shapes():
    cfg = ModelConfig(dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=24, vocab_size=512)
    mod = JEPAModule(build_model(cfg))
    seq = 16
    ids, mask = pad_batch([[3, 4, 5, 6, 7] * 2, [8, 9, 10] * 4, [11, 12]], max_len=seq)
    batch = collate_jepa([ids[0], ids[1], ids[2]], seq, 0.25, random.Random(0))
    input_ids, pad_mask, span_start, span_end = batch
    z_pred, z_tgt, _ = mod(input_ids, pad_mask, span_start, span_end)
    assert z_pred.shape == (3, cfg.dim)
    loss = jepa_cosine_loss(z_pred, z_tgt)
    loss.backward()
    h = torch.randn(3, seq, cfg.dim)
    pooled = pool_span_mean(h, pad_mask, span_start, span_end)
    assert torch.allclose(pooled.norm(dim=-1), torch.ones(3), atol=1e-4)


def test_smoke_pretrain_ckpt_loads_for_train_init(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_jepa_toy_data(data_dir)
    cfg = ModelConfig(
        dim=48,
        n_layers=2,
        n_heads=4,
        ffn_dim=96,
        mixer="conv",
        conv_stem=True,
        rel_pos=True,
        pool="attn",
        swiglu=True,
        max_len=32,
    )
    best = smoke_pretrain(data_dir, cfg=cfg, out_dir=tmp_path / "jepa", device="cpu", steps=2)
    model, tokenizer, _ = load_model(best, device="cpu")
    cli_cfg = ModelConfig(
        dim=48,
        n_layers=2,
        n_heads=4,
        ffn_dim=96,
        mixer="conv",
        conv_stem=True,
        rel_pos=True,
        pool="attn",
        swiglu=True,
        max_len=32,
        vocab_size=tokenizer.vocab_size,
    )
    _assert_init_compatible(model.cfg, cli_cfg, data_dir)