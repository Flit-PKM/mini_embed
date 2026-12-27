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


class SelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.dim % cfg.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.rel_pos = cfg.rel_pos
        self.qkv = make_linear(cfg.dim, 3 * cfg.dim, cfg.ternary)
        self.proj = make_linear(cfg.dim, cfg.dim, cfg.ternary)
        if cfg.rel_pos:
            self.rel_bias = nn.Embedding(2 * cfg.max_len - 1, cfg.n_heads)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.rel_pos:
            attn_mask = self._rel_mask(seq, pad_mask, x.dtype)
        else:
            # SDPA boolean mask: True means "do not attend".
            attn_mask = ~pad_mask[:, None, None, :].to(dtype=torch.bool)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.proj(out)

    def _rel_mask(self, seq: int, pad_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        device = pad_mask.device
        pos = torch.arange(seq, device=device)
        rel = (pos[:, None] - pos[None, :]).clamp(-seq + 1, seq - 1)
        rel = rel + (self.rel_bias.num_embeddings // 2)
        bias = self.rel_bias(rel).permute(2, 0, 1).unsqueeze(0).to(dtype=dtype)
        pad = pad_mask[:, None, None, :].to(dtype=torch.bool)
        return bias.masked_fill(~pad, torch.finfo(dtype).min)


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
        q = (F.elu(q) + 1).transpose(1, 2)
        k = (F.elu(k) + 1).transpose(1, 2)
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
        self.dw = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=3, padding=1, groups=cfg.dim)
        self.pw = make_linear(cfg.dim, cfg.dim, cfg.ternary)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        mask = pad_mask.unsqueeze(-1).to(dtype=x.dtype)
        h = (x * mask).transpose(1, 2)
        h = self.dw(h).transpose(1, 2)
        return self.pw(F.gelu(h)) * mask


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = make_linear(cfg.dim, cfg.ffn_dim, cfg.ternary)
        self.proj = make_linear(cfg.ffn_dim, cfg.dim, cfg.ternary)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.fc(x)))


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
        self.attn = make_token_mixer(cfg)
        self.mlp = MLP(cfg)
        if cfg.sphere:
            self.alpha_attn = nn.Parameter(torch.full((cfg.dim,), 0.1))
            self.alpha_mlp = nn.Parameter(torch.full((cfg.dim,), 0.1))
        else:
            self.norm1 = RMSNorm(cfg.dim)
            self.norm2 = RMSNorm(cfg.dim)

    def _mix(self, h: torch.Tensor, proposal: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        direction = l2norm(proposal)
        mixed = h + alpha * (direction - h)
        return l2norm(mixed)

    def forward(self, h: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        if self.sphere:
            h = self._mix(h, self.attn(h, pad_mask), self.alpha_attn)
            h = self._mix(h, self.mlp(h), self.alpha_mlp)
            return h
        h = h + self.attn(self.norm1(h), pad_mask)
        h = h + self.mlp(self.norm2(h))
        return h


class SphereEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=cfg.pad_id)
        self.pos = nn.Embedding(cfg.max_len, cfg.dim)
        n_blocks = 0 if cfg.mixer == "hash" else cfg.n_layers
        self.blocks = nn.ModuleList(SphereBlock(cfg) for _ in range(n_blocks))
        if cfg.mixer == "hash":
            self.hash_embed = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=cfg.pad_id)
            nn.init.normal_(self.hash_embed.weight, std=cfg.dim**-0.5)
        if cfg.conv_stem and cfg.mixer != "hash":
            self.stem = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=3, padding=1, groups=cfg.dim)
        if cfg.sparse:
            self.sparse_proj = nn.Linear(cfg.dim, 1)
        nn.init.normal_(self.tok.weight, std=cfg.dim**-0.5)
        nn.init.normal_(self.pos.weight, std=cfg.dim**-0.5)
        with torch.no_grad():
            self.tok.weight[cfg.pad_id].zero_()
            if cfg.mixer == "hash":
                self.hash_embed.weight[cfg.pad_id].zero_()

    def token_states(self, input_ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq = input_ids.shape
        if seq > self.cfg.max_len:
            raise ValueError(f"sequence length {seq} exceeds max_len {self.cfg.max_len}")
        if self.cfg.mixer == "hash":
            return self._hash_states(input_ids, pad_mask)
        pos = torch.arange(seq, device=input_ids.device).unsqueeze(0).expand(bsz, seq)
        h = self.tok(input_ids) + self.pos(pos)
        if self.cfg.conv_stem:
            mask = pad_mask.unsqueeze(-1).to(dtype=h.dtype)
            h = h + self.stem((h * mask).transpose(1, 2)).transpose(1, 2)
        if self.cfg.sphere:
            h = l2norm(h)
        for _ in range(self.cfg.n_loops):
            for block in self.blocks:
                h = block(h, pad_mask)
        return h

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
        mask = pad_mask.unsqueeze(-1).to(dtype=h.dtype)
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
        h = self.token_states(input_ids, pad_mask)
        return self.pool(h, pad_mask)

    def encode_sparse(
        self, input_ids: torch.Tensor, pad_mask: torch.Tensor, role: str = "doc"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del role
        h = self.token_states(input_ids, pad_mask)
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
        return self.query_encoder.tok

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
