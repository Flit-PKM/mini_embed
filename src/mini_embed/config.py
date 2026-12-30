from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PAD_ID = 0
VOCAB_SIZE = 8192
MAX_LEN = 128
DIM = 256
MIXERS = ("attn", "conv", "linear", "hash")
POOL_MODES = ("mean", "cls", "max", "first_last", "attn")
POS_KINDS = ("learned", "rope", "alibi")
# ~2/3 of 4*dim SwiGLU intermediate (dim=256 → 682)
SWIGLU_FFN_DIM = 682


@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    max_len: int = MAX_LEN
    dim: int = DIM
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: int = 1024
    sphere: bool = True
    ternary: bool = False
    pad_id: int = PAD_ID
    mixer: str = "attn"
    n_loops: int = 1
    rel_pos: bool = False
    conv_stem: bool = False
    asymmetric: bool = False
    sparse: bool = False
    matryoshka: bool = False
    pool: str = "mean"
    pos_kind: str = "learned"
    swiglu: bool = False
    no_ffn: bool = False
    conv_kernel: int = 3
    qk_norm: bool = False

    def __post_init__(self) -> None:
        if self.mixer not in MIXERS:
            raise ValueError(f"mixer must be one of {MIXERS}")
        if self.pool not in POOL_MODES:
            raise ValueError(f"pool must be one of {POOL_MODES}")
        if self.pos_kind not in POS_KINDS:
            raise ValueError(f"pos_kind must be one of {POS_KINDS}")
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1")
        if self.rel_pos and self.pos_kind != "learned":
            raise ValueError("rel_pos requires pos_kind='learned'")
        if self.pos_kind in ("rope", "alibi") and self.mixer != "attn":
            raise ValueError("rope/alibi require mixer='attn'")
        if self.conv_kernel < 3 or self.conv_kernel % 2 == 0:
            raise ValueError("conv_kernel must be an odd integer >= 3")
        if self.swiglu and self.ffn_dim == 1024:
            self.ffn_dim = SWIGLU_FFN_DIM

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**known)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]