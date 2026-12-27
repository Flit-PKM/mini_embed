from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PAD_ID = 0
VOCAB_SIZE = 8192
MAX_LEN = 128
DIM = 256
MIXERS = ("attn", "conv", "linear", "hash")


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

    def __post_init__(self) -> None:
        if self.mixer not in MIXERS:
            raise ValueError(f"mixer must be one of {MIXERS}")
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1")
        if self.rel_pos and self.mixer != "attn":
            raise ValueError("rel_pos requires mixer='attn'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ModelConfig:
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**known)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]
