from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from mini_embed.config import ModelConfig


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * x / rms


def ternarize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = weight.abs().mean().clamp_min(1e-5)
    codes = (weight / scale).round().clamp(-1, 1)
    return codes, scale


class TernaryLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.packed = False
        self.scale = 1.0
        nn.init.normal_(self.weight, std=in_features**-0.5)

    def quantized_weight(self) -> torch.Tensor:
        codes, scale = ternarize(self.weight)
        return codes * scale

    def pack(self, codes: torch.Tensor, scale: float) -> None:
        self.packed = True
        self.scale = float(scale)
        self.register_buffer("codes", codes.to(dtype=torch.float32), persistent=False)
        self.weight = nn.Parameter(torch.empty(0), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.packed and not self.training:
            return self.scale * F.linear(x, self.codes, self.bias)
        w_q = self.quantized_weight()
        weight = self.weight + (w_q - self.weight).detach()
        return F.linear(x, weight, self.bias)


def make_linear(in_f: int, out_f: int, ternary: bool) -> nn.Module:
    if ternary:
        return TernaryLinear(in_f, out_f, bias=False)
    return nn.Linear(in_f, out_f, bias=False)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def build_rope_cache(max_len: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (10000 ** (torch.arange(0, half, dtype=torch.float32) / half))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def apply_rope_cached(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq: int
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos[..., :seq, :].to(dtype=q.dtype, device=q.device)
    s = sin[..., :seq, :].to(dtype=q.dtype, device=q.device)
    return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s


def _alibi_slopes(n_heads: int) -> torch.Tensor:
    slopes = [2 ** (-8.0 * (i + 1) / n_heads) for i in range(n_heads)]
    return torch.tensor(slopes, dtype=torch.float32)


def build_alibi_bias(max_len: int, n_heads: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32)
    dist = (pos[None, :] - pos[:, None]).abs()
    slopes = _alibi_slopes(n_heads).view(n_heads, 1, 1)
    return (dist.unsqueeze(0) * (-slopes)).unsqueeze(0)


def build_rel_pos_index(max_len: int) -> torch.Tensor:
    pos = torch.arange(max_len)
    rel = (pos[:, None] - pos[None, :]).clamp(-max_len + 1, max_len - 1)
    return (rel + (max_len - 1)).to(torch.long)


class SequenceRelPosBias(nn.Module):
    """Relative position signal for non-attention mixers (mean pooled pair bias per token)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.rel_bias = nn.Embedding(2 * cfg.max_len - 1, cfg.dim)
        self.register_buffer(
            "rel_pos_idx", build_rel_pos_index(cfg.max_len), persistent=False
        )

    def forward(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        seq = h.size(1)
        idx = self.rel_pos_idx[:seq, :seq]
        pair = self.rel_bias(idx)
        key_mask = pad_mask.to(dtype=h.dtype)
        # Masked pair mean without materializing [B, T, T, D].
        bias = torch.einsum("tkd,bk->btd", pair, key_mask)
        denom = key_mask.sum(dim=-1, keepdim=True).clamp_min(1.0).unsqueeze(-1)
        return h + bias / denom


def _masked_depthwise_conv(
    h: torch.Tensor, pad_mask: torch.Tensor, conv: nn.Conv1d
) -> torch.Tensor:
    mask = pad_mask.unsqueeze(-1).to(dtype=h.dtype)
    h = h * mask
    y = conv(h.transpose(1, 2)).transpose(1, 2)
    return y * mask


class SelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.dim % cfg.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.max_len = cfg.max_len
        self.rel_pos = cfg.rel_pos
        self.pos_kind = cfg.pos_kind
        self.qkv = make_linear(cfg.dim, 3 * cfg.dim, cfg.ternary)
        self.proj = make_linear(cfg.dim, cfg.dim, cfg.ternary)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None
        if cfg.rel_pos:
            self.rel_bias = nn.Embedding(2 * cfg.max_len - 1, cfg.n_heads)
            self.register_buffer(
                "rel_pos_idx", build_rel_pos_index(cfg.max_len), persistent=False
            )
        else:
            self.rel_bias = None
            self.rel_pos_idx = None
        if cfg.pos_kind == "rope":
            cos, sin = build_rope_cache(cfg.max_len, self.head_dim)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        if cfg.pos_kind == "alibi":
            bias = build_alibi_bias(cfg.max_len, cfg.n_heads)
            self.register_buffer("alibi_bias", bias, persistent=False)

    def _norm_qk(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_norm is None:
            return q, k
        q = self.q_norm(q.transpose(1, 2)).transpose(1, 2)
        k = self.k_norm(k.transpose(1, 2)).transpose(1, 2)
        return q, k

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.pos_kind == "rope":
            q, k = apply_rope_cached(q, k, self.rope_cos, self.rope_sin, seq)
        q, k = self._norm_qk(q, k)
        if self.rel_pos:
            idx = self.rel_pos_idx[:seq, :seq]
            attn_mask = self.rel_bias(idx).permute(2, 0, 1).unsqueeze(0).to(dtype=x.dtype)
        elif self.pos_kind == "alibi":
            attn_mask = self.alibi_bias[:, :, :seq, :seq].to(dtype=x.dtype)
        else:
            bool_mask = ~pad_mask[:, None, None, :].to(dtype=torch.bool)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask)
            out = out.transpose(1, 2).contiguous().view(bsz, seq, dim)
            return self.proj(out)
        pad = pad_mask[:, None, None, :].to(dtype=torch.bool)
        attn_mask = attn_mask.masked_fill(~pad, torch.finfo(x.dtype).min)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.proj(out)


class LinearAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.dim % cfg.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.qkv = make_linear(cfg.dim, 3 * cfg.dim, cfg.ternary)
        self.proj = make_linear(cfg.dim, cfg.dim, cfg.ternary)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = F.elu(q) + 1
        k = F.elu(k) + 1
        mask = pad_mask[:, :, None, None].to(dtype=q.dtype)
        q = q * mask
        k = k * mask
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        mask = pad_mask[:, None, :, None].to(dtype=q.dtype)
        k = k * mask
        v = v * mask
        kv = torch.einsum("bhnd,bhne->bhde", k, v)
        k_sum = k.sum(dim=2)
        numer = torch.einsum("bhnd,bhde->bhne", q, kv)
        denom = torch.einsum("bhnd,bhd->bhn", q, k_sum).clamp_min(1e-6).unsqueeze(-1)
        out = (numer / denom).transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.proj(out)


class ConvMixer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        k = cfg.conv_kernel
        pad = k // 2
        self.dw = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=k, padding=pad, groups=cfg.dim)
        self.pw = make_linear(cfg.dim, cfg.dim, cfg.ternary)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        mask = pad_mask.unsqueeze(-1).to(dtype=x.dtype)
        h = _masked_depthwise_conv(x, pad_mask, self.dw)
        return self.pw(F.gelu(h)) * mask


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = make_linear(cfg.dim, cfg.ffn_dim, cfg.ternary)
        self.proj = make_linear(cfg.ffn_dim, cfg.dim, cfg.ternary)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.fc(x)))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = make_linear(cfg.dim, cfg.ffn_dim, cfg.ternary)
        self.up = make_linear(cfg.dim, cfg.ffn_dim, cfg.ternary)
        self.proj = make_linear(cfg.ffn_dim, cfg.dim, cfg.ternary)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.silu(self.gate(x)) * self.up(x))


def make_ffn(cfg: ModelConfig) -> nn.Module:
    return SwiGLU(cfg) if cfg.swiglu else MLP(cfg)


def make_token_mixer(cfg: ModelConfig) -> nn.Module:
    if cfg.mixer == "conv":
        return ConvMixer(cfg)
    if cfg.mixer == "linear":
        return LinearAttention(cfg)
    return SelfAttention(cfg)


class SphereBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.sphere = cfg.sphere
        self.no_ffn = cfg.no_ffn
        self.attn = make_token_mixer(cfg)
        self.mlp = None if cfg.no_ffn else make_ffn(cfg)
        if cfg.sphere:
            self.alpha_attn = nn.Parameter(torch.full((cfg.dim,), 0.1))
            if not cfg.no_ffn:
                self.alpha_mlp = nn.Parameter(torch.full((cfg.dim,), 0.1))
        else:
            self.norm1 = RMSNorm(cfg.dim)
            if not cfg.no_ffn:
                self.norm2 = RMSNorm(cfg.dim)

    def _mix(self, h: torch.Tensor, proposal: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        direction = l2norm(proposal)
        mixed = h + alpha * (direction - h)
        return l2norm(mixed)

    def forward(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        if self.sphere:
            h = self._mix(h, self.attn(h, pad_mask), self.alpha_attn)
            if self.mlp is not None:
                h = self._mix(h, self.mlp(h), self.alpha_mlp)
            return h
        h = h + self.attn(self.norm1(h), pad_mask)
        if self.mlp is not None:
            h = h + self.mlp(self.norm2(h))
        return h


class SphereEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        is_hash = cfg.mixer == "hash"
        if is_hash:
            self._tok = None
            self.pos = None
            self.hash_embed = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=cfg.pad_id)
            nn.init.normal_(self.hash_embed.weight, std=cfg.dim**-0.5)
        else:
            self._tok = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=cfg.pad_id)
            if cfg.pos_kind == "learned":
                self.pos = nn.Embedding(cfg.max_len, cfg.dim)
            else:
                self.pos = None
        n_blocks = 0 if is_hash else cfg.n_layers
        self.blocks = nn.ModuleList(SphereBlock(cfg) for _ in range(n_blocks))
        if cfg.conv_stem and not is_hash:
            k = cfg.conv_kernel
            self.stem = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=k, padding=k // 2, groups=cfg.dim)
        else:
            self.stem = None
        self.seq_rel_pos: SequenceRelPosBias | None = None
        if cfg.rel_pos and cfg.mixer != "attn" and not is_hash:
            self.seq_rel_pos = SequenceRelPosBias(cfg)
        if cfg.sparse:
            self.sparse_proj = nn.Linear(cfg.dim, 1)
        if cfg.pool == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
            nn.init.normal_(self.cls_token, std=cfg.dim**-0.5)
        if cfg.pool == "attn":
            self.pool_query = nn.Parameter(torch.zeros(cfg.dim))
        if is_hash:
            with torch.no_grad():
                self.hash_embed.weight[cfg.pad_id].zero_()
        else:
            assert self._tok is not None
            nn.init.normal_(self._tok.weight, std=cfg.dim**-0.5)
            if self.pos is not None:
                nn.init.normal_(self.pos.weight, std=cfg.dim**-0.5)
            with torch.no_grad():
                self._tok.weight[cfg.pad_id].zero_()

    @property
    def tok(self) -> nn.Embedding:
        if self.cfg.mixer == "hash":
            return self.hash_embed
        assert self._tok is not None
        return self._tok

    @property
    def embedding(self) -> nn.Embedding:
        return self.tok

    def _maybe_prepend_cls(
        self,
        h: torch.Tensor,
        pad_mask: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.cfg.pool != "cls":
            return h, pad_mask, input_ids
        bsz = h.size(0)
        cls = l2norm(self.cls_token).expand(bsz, 1, -1)
        h = torch.cat([cls, h[:, :-1, :]], dim=1)
        pad_mask = torch.cat([pad_mask.new_ones(bsz, 1), pad_mask[:, :-1]], dim=1)
        pad_tok = input_ids.new_full((bsz, 1), self.cfg.pad_id)
        input_ids = torch.cat([pad_tok, input_ids[:, :-1]], dim=1)
        return h, pad_mask, input_ids

    def token_states(
        self,
        input_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        token_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq = input_ids.shape
        if seq > self.cfg.max_len:
            raise ValueError(f"sequence length {seq} exceeds max_len {self.cfg.max_len}")
        if self.cfg.mixer == "hash":
            return self._hash_states(input_ids, pad_mask), pad_mask, input_ids
        pos = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(bsz, seq)
        h = token_embeds if token_embeds is not None else self.tok(input_ids)
        if self.pos is not None:
            h = h + self.pos(pos)
        if self.seq_rel_pos is not None:
            h = self.seq_rel_pos(h, pad_mask)
        if self.stem is not None:
            h = h + _masked_depthwise_conv(h, pad_mask, self.stem)
        if self.cfg.sphere:
            h = l2norm(h)
        h, pad_mask, input_ids = self._maybe_prepend_cls(h, pad_mask, input_ids)
        for _ in range(self.cfg.n_loops):
            for block in self.blocks:
                h = block(h, pad_mask)
        return h, pad_mask, input_ids

    def _hash_states(self, input_ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        buckets = input_ids.clamp_min(0) % self.cfg.vocab_size
        h = self.hash_embed(buckets)
        if input_ids.size(1) > 1:
            pair = (input_ids[:, :-1] * 257 + input_ids[:, 1:]).clamp_min(0) % self.cfg.vocab_size
            pair_h = self.hash_embed(pair)
            h = h.clone()
            h[:, 1:] = h[:, 1:] + pair_h
        mask = pad_mask.unsqueeze(-1).to(dtype=h.dtype)
        return h * mask

    def pool(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        mode = self.cfg.pool
        mask = pad_mask.unsqueeze(-1).to(dtype=h.dtype)
        if mode == "cls":
            return l2norm(h[:, 0])
        if mode == "max":
            neg_inf = torch.finfo(h.dtype).min
            masked = h.masked_fill(~pad_mask.unsqueeze(-1).bool(), neg_inf)
            return l2norm(masked.max(dim=1).values)
        if mode == "first_last":
            bsz = h.size(0)
            first = h[:, 0]
            last_idx = pad_mask.sum(dim=1).clamp_min(1) - 1
            last = h[torch.arange(bsz, device=h.device), last_idx]
            return l2norm(0.5 * (first + last))
        if mode == "attn":
            masked_h = h * mask
            denom = mask.sum(dim=1).clamp_min(1.0)
            mean = masked_h.sum(dim=1) / denom
            q = self.pool_query + mean.detach()
            scores = (h * q.unsqueeze(1)).sum(dim=-1)
            scores = scores.masked_fill(~pad_mask.bool(), torch.finfo(h.dtype).min)
            weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
            pooled = (h * weights).sum(dim=1)
            return l2norm(pooled)
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return l2norm(pooled)

    def sparse_vec(
        self, h: torch.Tensor, input_ids: torch.Tensor, pad_mask: torch.Tensor
    ) -> torch.Tensor:
        weights = F.relu(self.sparse_proj(h)).squeeze(-1) * pad_mask.to(dtype=h.dtype)
        sparse = h.new_zeros(h.size(0), self.cfg.vocab_size)
        sparse.scatter_add_(1, input_ids.clamp(min=0, max=self.cfg.vocab_size - 1), weights)
        return l2norm(sparse)

    def forward(
        self,
        input_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        role: str = "doc",
    ) -> torch.Tensor:
        del role
        h, pad_mask, _ = self.token_states(input_ids, pad_mask)
        return self.pool(h, pad_mask)

    def encode_sparse(
        self, input_ids: torch.Tensor, pad_mask: torch.Tensor, role: str = "doc"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del role
        h, pad_mask, input_ids = self.token_states(input_ids, pad_mask)
        dense = self.pool(h, pad_mask)
        if not self.cfg.sparse:
            sparse = dense.new_zeros(dense.size(0), self.cfg.vocab_size)
            return dense, sparse
        return dense, self.sparse_vec(h, input_ids, pad_mask)

    def set_ternary(self, enabled: bool) -> None:
        self.cfg.ternary = enabled
        _swap_linears(self, enabled)


class DualEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.query_encoder = SphereEncoder(cfg)
        self.doc_encoder = SphereEncoder(cfg)

    @property
    def tok(self) -> nn.Embedding:
        return self.query_encoder.embedding

    def _tower(self, role: str) -> SphereEncoder:
        return self.query_encoder if role == "query" else self.doc_encoder

    def forward(
        self,
        input_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        role: str = "doc",
    ) -> torch.Tensor:
        return self._tower(role)(input_ids, pad_mask)

    def encode_sparse(
        self, input_ids: torch.Tensor, pad_mask: torch.Tensor, role: str = "doc"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._tower(role).encode_sparse(input_ids, pad_mask)

    def set_ternary(self, enabled: bool) -> None:
        self.cfg.ternary = enabled
        self.query_encoder.set_ternary(enabled)
        self.doc_encoder.set_ternary(enabled)


def build_model(cfg: ModelConfig) -> SphereEncoder | DualEncoder:
    if cfg.asymmetric:
        return DualEncoder(cfg)
    return SphereEncoder(cfg)


def checkpoint_state_dict(model: SphereEncoder | DualEncoder) -> dict[str, torch.Tensor]:
    """State dict for disk; hash models omit unused transformer embeddings."""
    state = model.state_dict()
    if isinstance(model, DualEncoder):
        return state

    def _strip(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if model.cfg.mixer != "hash":
            return sd
        drop = ("tok.", "pos.")
        return {k: v for k, v in sd.items() if not any(k.startswith(p) for p in drop)}

    return _strip(state)


def _swap_linears(module: nn.Module, ternary: bool) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.Linear, TernaryLinear)):
            if child.weight.numel() == 0:
                continue
            in_f = child.weight.shape[1]
            out_f = child.weight.shape[0]
            replacement = make_linear(in_f, out_f, ternary)
            replacement.weight.data.copy_(child.weight.data)
            setattr(module, name, replacement)
        else:
            _swap_linears(child, ternary)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())