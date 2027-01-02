import torch

from mini_embed.checkpoint import load_model, save_checkpoint
from mini_embed.config import ModelConfig
from mini_embed.model import (
    DualEncoder,
    SequenceRelPosBias,
    SphereEncoder,
    TernaryLinear,
    build_model,
    l2norm,
    ternarize,
)
from mini_embed.tokenizer import train_bpe


def _batch(cfg: ModelConfig, batch: int = 3, seq: int = 7):
    ids = torch.randint(1, cfg.vocab_size, (batch, seq))
    mask = torch.ones(batch, seq, dtype=torch.long)
    mask[0, -2:] = 0
    ids[0, -2:] = cfg.pad_id
    return ids, mask


def test_sphere_block_norms_and_unit_outputs():
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=16)
    model = SphereEncoder(cfg)
    ids, mask = _batch(cfg)
    seq = ids.size(1)
    pos_idx = torch.arange(seq).unsqueeze(0)
    h = model.tok(ids)
    if model.pos is not None:
        h = h + model.pos(pos_idx)
    h = l2norm(h)
    pad = mask
    for block in model.blocks:
        h = block(h, pad)
        norms = h.norm(dim=-1)
        real = pad.bool()
        assert torch.allclose(norms[real], torch.ones_like(norms[real]), atol=1e-4)
    out = model(ids, mask)
    assert out.shape == (3, 32)
    assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-4)
    assert torch.isfinite(out).all()


def test_ternary_alphabet():
    layer = TernaryLinear(8, 4)
    codes, scale = ternarize(layer.weight.detach())
    assert set(codes.unique().tolist()).issubset({-1.0, 0.0, 1.0})
    q = layer.quantized_weight()
    unique = set((q / scale).round().clamp(-1, 1).unique().tolist())
    assert unique.issubset({-1.0, 0.0, 1.0})


def test_output_only_twin_still_unit_norm():
    cfg = ModelConfig(
        vocab_size=512, dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=16, sphere=False
    )
    model = SphereEncoder(cfg)
    ids, mask = _batch(cfg)
    out = model(ids, mask)
    assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-4)


def test_experiment_mixers_emit_unit_vectors():
    ids_mask = None
    for mixer in ("attn", "conv", "linear", "hash"):
        cfg = ModelConfig(
            vocab_size=512,
            dim=32,
            n_layers=2,
            n_heads=4,
            ffn_dim=64,
            max_len=16,
            mixer=mixer,
            n_loops=2,
            rel_pos=mixer == "attn",
            conv_stem=mixer != "hash",
            sparse=True,
        )
        model = SphereEncoder(cfg)
        ids, mask = _batch(cfg)
        ids_mask = (ids, mask)
        out = model(ids, mask)
        dense, sparse = model.encode_sparse(ids, mask)
        assert out.shape == (3, 32)
        assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-4)
        assert torch.isfinite(out).all()
        assert sparse.shape == (3, 512)
        assert torch.allclose(dense, out, atol=1e-5)
    assert ids_mask is not None


def test_asymmetric_towers_unit_norm():
    cfg = ModelConfig(
        vocab_size=512, dim=32, n_layers=1, n_heads=4, ffn_dim=64, max_len=16, asymmetric=True
    )
    model = DualEncoder(cfg)
    ids, mask = _batch(cfg)
    q = model(ids, mask, role="query")
    d = model(ids, mask, role="doc")
    assert torch.allclose(q.norm(dim=-1), torch.ones(3), atol=1e-4)
    assert torch.allclose(d.norm(dim=-1), torch.ones(3), atol=1e-4)


def test_packed_ternary_cpu_load(tmp_path):
    cfg = ModelConfig(
        vocab_size=512, dim=32, n_layers=1, n_heads=4, ffn_dim=64, max_len=16, ternary=True
    )
    model = SphereEncoder(cfg)
    tok = train_bpe(["packed ternary checkpoint text"], vocab_size=512)
    save_checkpoint(tmp_path / "ternary", model, tok)
    loaded, _, _ = load_model(tmp_path / "ternary", device="cpu")
    ids, mask = _batch(cfg)
    out = loaded(ids, mask)
    assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-4)
    packed = [m for m in loaded.modules() if isinstance(m, TernaryLinear)]
    assert packed and all(m.packed for m in packed)
    assert build_model(cfg).cfg.ternary is True
    latent, _, _ = load_model(tmp_path / "ternary", device="cpu", packed=False)
    assert all(not m.packed for m in latent.modules() if isinstance(m, TernaryLinear))
    if torch.cuda.is_available():
        gpu, _, _ = load_model(tmp_path / "ternary", device="cuda")
        assert all(m.packed for m in gpu.modules() if isinstance(m, TernaryLinear))
        gpu_out = gpu(ids.to("cuda"), mask.to("cuda")).cpu()
        assert torch.allclose(out, gpu_out, atol=1e-4)


def test_seq_rel_pos_matches_masked_pair_mean():
    cfg = ModelConfig(
        vocab_size=512,
        dim=32,
        n_layers=1,
        n_heads=4,
        ffn_dim=64,
        max_len=16,
        mixer="conv",
        rel_pos=True,
        conv_stem=True,
    )
    mod = SequenceRelPosBias(cfg)
    h = torch.randn(3, 7, cfg.dim)
    mask = torch.ones(3, 7)
    mask[0, -2:] = 0
    pair = mod.rel_bias(mod.rel_pos_idx[:7, :7])
    key_mask = mask.to(dtype=h.dtype)
    weighted = pair.unsqueeze(0) * key_mask.unsqueeze(1).unsqueeze(-1)
    denom = key_mask.sum(dim=-1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
    expected = h + weighted.sum(dim=2) / denom
    got = mod(h, mask)
    assert torch.allclose(got, expected, atol=1e-5)


def test_phase1_building_blocks_unit_outputs():
    tiny = dict(vocab_size=512, dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=16)
    ids, mask = _batch(ModelConfig(**tiny))
    variants = [
        ModelConfig(**tiny, pos_kind="rope"),
        ModelConfig(**tiny, pos_kind="alibi"),
        ModelConfig(**tiny, pool="cls"),
        ModelConfig(**tiny, swiglu=True),
        ModelConfig(**tiny, no_ffn=True),
        ModelConfig(**tiny, mixer="conv", conv_kernel=5),
        ModelConfig(
            **tiny,
            mixer="conv",
            rel_pos=True,
            conv_stem=True,
            pool="attn",
            swiglu=True,
        ),
        ModelConfig(**tiny, mixer="linear", rel_pos=True, conv_stem=True, pool="attn"),
    ]
    for cfg in variants:
        model = SphereEncoder(cfg)
        out = model(ids, mask)
        assert torch.allclose(out.norm(dim=-1), torch.ones(3), atol=1e-4)
