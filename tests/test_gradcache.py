"""GradCache InfoNCE matches the non-GradCache path, including the queue."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from mini_embed.config import ModelConfig
from mini_embed.model import build_model, l2norm
from mini_embed.tokenizer import train_bpe
from mini_embed.train import _rng_state, gradcache_nce_step, info_nce, train


class _DropoutEncoder(nn.Module):
    def __init__(self, inner: nn.Module, p: float = 0.5):
        super().__init__()
        self.inner = inner
        self.drop = nn.Dropout(p)

    def forward(self, ids, mask, role: str = "doc"):
        return l2norm(self.drop(self.inner(ids, mask, role=role)))


def _batch(bsz: int = 4, seq: int = 8, device: torch.device | None = None):
    device = device or torch.device("cpu")
    q_ids = torch.randint(1, 100, (bsz, seq), device=device)
    q_mask = torch.ones(bsz, seq, dtype=torch.long, device=device)
    d_ids = torch.randint(1, 100, (bsz, seq), device=device)
    d_mask = torch.ones(bsz, seq, dtype=torch.long, device=device)
    return q_ids, q_mask, d_ids, d_mask


def _micros(q_ids, q_mask, d_ids, d_mask, pos, chunk: int):
    out = []
    for start in range(0, q_ids.size(0), chunk):
        sl = slice(start, start + chunk)
        out.append((q_ids[sl], q_mask[sl], d_ids[sl], d_mask[sl], pos[sl]))
    return out


def _encode_chunked(model, micros):
    qs, ds = [], []
    for q_ids, q_mask, d_ids, d_mask, _ in micros:
        qs.append(model(q_ids, q_mask, role="query"))
        ds.append(model(d_ids, d_mask, role="doc"))
    return torch.cat(qs, dim=0), torch.cat(ds, dim=0)


def _param_grads(model: nn.Module) -> list[torch.Tensor]:
    return [p.grad.detach().clone() for p in model.parameters() if p.requires_grad]


def _assert_grads_close(got: list[torch.Tensor], ref: list[torch.Tensor], atol: float = 1e-5):
    assert len(got) == len(ref)
    for g, r in zip(got, ref, strict=True):
        assert torch.allclose(g, r, atol=atol, rtol=1e-4)


def _ref_step(model, micros, pos, temperature, queue=None, queue_keys=None):
    model.zero_grad(set_to_none=True)
    q, d = _encode_chunked(model, micros)
    loss = info_nce(q, d, temperature, queue, pos, queue_keys)
    loss.backward()
    return loss.detach(), _param_grads(model)


def test_gradcache_finite_and_backward():
    cfg = ModelConfig(dim=16, n_layers=1, n_heads=2, ffn_dim=32, max_len=16, vocab_size=128)
    model = build_model(cfg)
    model.train()
    q_ids, q_mask, d_ids, d_mask = _batch()
    pos = torch.arange(4)
    micro = _micros(q_ids, q_mask, d_ids, d_mask, pos, 2)
    one = [(q_ids, q_mask, d_ids, d_mask, pos)]
    model.zero_grad(set_to_none=True)
    ref = info_nce(
        model(q_ids, q_mask, role="query"),
        model(d_ids, d_mask, role="doc"),
        0.05,
        None,
        pos,
    )
    gc, _ = gradcache_nce_step(model, micro, 0.05, pos, info_nce, cfg)
    assert torch.isfinite(ref)
    assert torch.isfinite(gc)
    assert any(p.grad is not None for p in model.parameters())
    model.zero_grad(set_to_none=True)
    single, _ = gradcache_nce_step(model, one, 0.05, pos, info_nce, cfg)
    assert torch.allclose(ref, single, atol=1e-5)


def _parity(
    *,
    queue: torch.Tensor | None = None,
    queue_keys: torch.Tensor | None = None,
    pos: torch.Tensor | None = None,
    dropout: bool = False,
):
    torch.manual_seed(0)
    cfg = ModelConfig(dim=16, n_layers=1, n_heads=2, ffn_dim=32, max_len=16, vocab_size=128)
    inner = build_model(cfg)
    model = _DropoutEncoder(inner) if dropout else inner
    model.train()
    q_ids, q_mask, d_ids, d_mask = _batch()
    pos = torch.arange(4) if pos is None else pos
    micros = _micros(q_ids, q_mask, d_ids, d_mask, pos, 2)
    rng = _rng_state()
    ref_loss, ref_grads = _ref_step(model, micros, pos, 0.05, queue, queue_keys)
    from mini_embed.train import _restore_rng

    _restore_rng(rng)
    model.zero_grad(set_to_none=True)
    gc_loss, docs = gradcache_nce_step(
        model,
        micros,
        0.05,
        pos,
        info_nce,
        cfg,
        queue=queue,
        queue_keys=queue_keys,
    )
    assert torch.allclose(gc_loss, ref_loss, atol=1e-5, rtol=1e-4)
    _assert_grads_close(_param_grads(model), ref_grads)
    assert docs.shape[0] == 4


def test_gradcache_matches_plain_loss_and_grads_queue_off():
    _parity()


def test_gradcache_matches_plain_with_group_masking():
    _parity(pos=torch.tensor([0, 0, 1, 2]))


def test_gradcache_matches_plain_with_queue_and_group_masking():
    torch.manual_seed(1)
    queue = l2norm(torch.randn(3, 16))
    queue_keys = torch.tensor([0, 7, 1])
    _parity(
        queue=queue,
        queue_keys=queue_keys,
        pos=torch.tensor([0, 0, 1, 2]),
    )


def test_gradcache_matches_plain_with_dropout_rng_restore():
    _parity(dropout=True, pos=torch.tensor([0, 0, 1, 2]))
    queue = l2norm(torch.randn(2, 16))
    _parity(
        dropout=True,
        queue=queue,
        queue_keys=torch.tensor([0, 3]),
        pos=torch.tensor([0, 0, 1, 2]),
    )


def test_train_gradcache_with_queue_runs(tmp_path: Path):
    texts = []
    rows = []
    for i in range(16):
        query = f"topic {i} uniquephrase{i}"
        positive = f"document about topic {i} uniquephrase{i} details"
        rows.append({"query": query, "positive": positive, "article": str(i // 2)})
        texts.extend([query, positive])
    tok = train_bpe(texts, vocab_size=512)
    tok.save(tmp_path / "tokenizer.json")
    for name in ("pairs_train.jsonl", "pairs_val.jsonl"):
        with (tmp_path / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=1, n_heads=4, ffn_dim=64, max_len=32)
    ckpt = train(
        data_dir=tmp_path,
        out_dir=tmp_path / "run",
        stage="float",
        batch_size=4,
        global_batch_size=8,
        cache_chunk_size=4,
        queue_size=8,
        max_steps=2,
        eval_every=2,
        device="cpu",
        cfg=cfg,
    )
    assert ckpt.exists()
