"""Group-id masking of false-negative contrastive pairs."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mini_embed.model import l2norm
from mini_embed.train import (
    NegQueue,
    PairDataset,
    count_masked_false_negatives,
    info_nce,
    pair_group_key,
)


class _Tok:
    def encode(self, text: str, max_len: int = 32) -> list[int]:
        return [1, 2, 3][:max_len]


def test_pair_group_key_prefers_group_then_article_then_positive_hash():
    assert pair_group_key({"positive": "p", "group": "g", "article": "a"}) == "g"
    assert pair_group_key({"positive": "p", "group_id": "gid", "article": "a"}) == "gid"
    assert pair_group_key({"positive": "p", "article": "wiki-1"}) == "wiki-1"
    hashed = pair_group_key({"positive": "same passage"})
    assert hashed == pair_group_key({"positive": "same passage"})
    assert hashed != pair_group_key({"positive": "other passage"})
    assert hashed.startswith("pos:")


def test_pair_dataset_maps_groups_and_falls_back_to_positive_hash():
    rows = [
        {"query": "q1", "positive": "lead one", "article": "42"},
        {"query": "q2", "positive": "later chunk", "article": "42"},
        {"query": "q3", "positive": "shared human positive"},
        {"query": "q4", "positive": "shared human positive"},
        {"query": "q5", "positive": "other human positive"},
        {"query": "q6", "positive": "v2 passage a", "group": "doc-9"},
        {"query": "q7", "positive": "v2 passage b", "group": "doc-9"},
    ]
    ds = PairDataset(rows, _Tok(), max_len=8)
    keys = [pair[2] for pair in ds.pairs]
    assert keys[0] == keys[1]
    assert keys[2] == keys[3]
    assert keys[2] != keys[4]
    assert keys[5] == keys[6]
    assert keys[0] != keys[2]
    assert keys[0] != keys[5]


def test_info_nce_masks_same_group_in_batch():
    q = l2norm(torch.tensor([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]]))
    d = l2norm(torch.tensor([[1.0, 0.0], [0.95, 0.05], [0.0, 1.0]]))
    same_group = torch.tensor([0, 0, 1])
    unique = torch.tensor([0, 1, 2])
    masked = info_nce(q, d, temperature=0.05, pos_keys=same_group)
    unmasked = info_nce(q, d, temperature=0.05, pos_keys=unique)
    assert torch.isfinite(masked)
    assert masked < unmasked
    assert count_masked_false_negatives(same_group) == 2
    # Diagonal stays a positive: masking it would make the loss non-finite or huge.
    logits = q @ d.T / 0.05
    logits = logits.clone()
    logits[0, 1] = torch.finfo(logits.dtype).min
    logits[1, 0] = torch.finfo(logits.dtype).min
    expected = F.cross_entropy(logits, torch.arange(3))
    assert torch.allclose(masked, expected, atol=1e-5)


def test_queue_masks_same_group_including_sibling_passage():
    q = l2norm(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    d = l2norm(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
    sibling = l2norm(torch.tensor([[0.99, 0.01]]))
    pos_keys = torch.tensor([0, 1])
    queue_keys = torch.tensor([0])
    masked = info_nce(
        q, d, temperature=0.05, queue=sibling, pos_keys=pos_keys, queue_keys=queue_keys
    )
    unmasked = info_nce(q, d, temperature=0.05, queue=sibling, pos_keys=pos_keys)
    assert torch.isfinite(masked)
    assert masked < unmasked
    assert count_masked_false_negatives(pos_keys, queue_keys) == 1

    logits = q @ torch.cat([d, sibling], dim=0).T / 0.05
    logits = logits.clone()
    logits[0, 2] = torch.finfo(logits.dtype).min
    expected = F.cross_entropy(logits, torch.arange(2))
    assert torch.allclose(masked, expected, atol=1e-5)


def test_neg_queue_keeps_group_ids_and_does_not_see_current_batch():
    queue = NegQueue(4, 2, "cpu")
    assert queue.get() is None
    assert queue.get_keys() is None

    first_docs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    first_keys = torch.tensor([3, 4])
    # Current step reads the queue before enqueue, so this batch is absent.
    assert queue.get() is None
    queue.enqueue(first_docs, first_keys)
    assert torch.equal(queue.get_keys(), first_keys)
    assert torch.allclose(queue.get(), first_docs)

    queue.enqueue(torch.tensor([[0.5, 0.5], [0.2, 0.8]]), torch.tensor([5, 3]))
    keys = queue.get_keys()
    assert keys is not None
    assert set(keys.tolist()) == {3, 4, 5}

    # Wrap: oldest slots drop, remaining keys stay aligned with their vectors.
    queue.enqueue(torch.tensor([[9.0, 0.0], [0.0, 9.0]]), torch.tensor([8, 9]))
    keys = queue.get_keys()
    vecs = queue.get()
    assert keys is not None and vecs is not None
    assert keys.tolist() == [8, 9, 5, 3]
    assert torch.allclose(vecs[0], torch.tensor([9.0, 0.0]))
    assert torch.allclose(vecs[1], torch.tensor([0.0, 9.0]))
