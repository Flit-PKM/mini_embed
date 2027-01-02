"""GradCache InfoNCE matches full batch on tiny model."""

from __future__ import annotations

import torch

from mini_embed.config import ModelConfig
from mini_embed.model import build_model
from mini_embed.train import gradcache_nce_step, info_nce


def test_gradcache_finite_and_backward():
    cfg = ModelConfig(dim=16, n_layers=1, n_heads=2, ffn_dim=32, max_len=16, vocab_size=128)
    model = build_model(cfg)
    model.train()
    b, seq = 4, 8
    dev = torch.device("cpu")
    q_ids = torch.randint(1, 100, (b, seq), device=dev)
    q_mask = torch.ones(b, seq, dtype=torch.long, device=dev)
    d_ids = torch.randint(1, 100, (b, seq), device=dev)
    d_mask = torch.ones(b, seq, dtype=torch.long, device=dev)
    pos = torch.arange(b, device=dev)
    micro = [
        (q_ids[:2], q_mask[:2], d_ids[:2], d_mask[:2], pos[:2]),
        (q_ids[2:], q_mask[2:], d_ids[2:], d_mask[2:], pos[2:]),
    ]
    one = [(q_ids, q_mask, d_ids, d_mask, pos)]
    ref = info_nce(
        model(q_ids, q_mask, role="query"),
        model(d_ids, d_mask, role="doc"),
        0.05,
        None,
        pos,
    )
    gc = gradcache_nce_step(model, micro, 0.05, pos, info_nce, cfg)
    single = gradcache_nce_step(model, one, 0.05, pos, info_nce, cfg)
    assert torch.isfinite(ref)
    assert torch.isfinite(gc)
    assert torch.allclose(ref, single, atol=1e-5)
    gc.backward()