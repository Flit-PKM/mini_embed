import pytest

from mini_embed.config import ModelConfig


def test_rel_pos_requires_learned_positions():
    with pytest.raises(ValueError, match="rel_pos requires pos_kind"):
        ModelConfig(rel_pos=True, pos_kind="rope")


def test_rope_requires_attn_mixer():
    with pytest.raises(ValueError, match="rope/alibi require"):
        ModelConfig(pos_kind="rope", mixer="conv")


def test_rel_pos_allows_non_attn_mixer():
    ModelConfig(rel_pos=True, mixer="conv")
    ModelConfig(rel_pos=True, mixer="linear")