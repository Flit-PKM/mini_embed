"""Parse architecture flags for smoke tests (mirrors smoke-train CLI)."""

from __future__ import annotations

import argparse

from mini_embed.cli import _add_model_arch_args, _cfg_from_train_args
from mini_embed.config import ModelConfig


def cfg_from_arch_argv(argv: list[str]) -> tuple[ModelConfig, bool, int]:
    parser = argparse.ArgumentParser()
    _add_model_arch_args(parser)
    parser.add_argument("--queue-size", type=int, default=0)
    args = parser.parse_args(argv)
    return _cfg_from_train_args(args), not args.no_sphere, int(args.queue_size)