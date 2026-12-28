from mini_embed.train import (
    VAL_CHECKPOINT_RARE_WEIGHT,
    VAL_CHECKPOINT_TITLE_WEIGHT,
    val_checkpoint_score,
)


def test_val_checkpoint_score_weights():
    assert VAL_CHECKPOINT_TITLE_WEIGHT + VAL_CHECKPOINT_RARE_WEIGHT == 1.0
    assert val_checkpoint_score(1.0, 0.0) == VAL_CHECKPOINT_TITLE_WEIGHT
    assert val_checkpoint_score(0.0, 1.0) == VAL_CHECKPOINT_RARE_WEIGHT
    assert val_checkpoint_score(0.897, 0.627) == 0.4 * 0.897 + 0.6 * 0.627


def test_val_checkpoint_prefers_rare_when_title_tied():
    low_rare = val_checkpoint_score(0.90, 0.55)
    high_rare = val_checkpoint_score(0.90, 0.72)
    assert high_rare > low_rare