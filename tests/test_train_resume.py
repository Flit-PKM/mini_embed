import json
from pathlib import Path

import pytest
import torch

from mini_embed.checkpoint import load_model
from mini_embed.config import ModelConfig
from mini_embed.tokenizer import train_bpe
from mini_embed.train import train


def _write_toy_data(tmp: Path) -> None:
    texts = []
    rows = []
    for i in range(32):
        query = f"topic {i} uniquephrase{i}"
        positive = f"document about topic {i} uniquephrase{i} details"
        rows.append({"query": query, "positive": positive, "source": "toy"})
        texts.extend([query, positive])
    tok = train_bpe(texts, vocab_size=512)
    tok.save(tmp / "tokenizer.json")
    with (tmp / "pairs_train.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    with (tmp / "pairs_val.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def test_resume_matches_uninterrupted_train(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_toy_data(data_dir)
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=1, n_heads=4, ffn_dim=64, max_len=32)
    common = dict(
        data_dir=data_dir,
        stage="float",
        batch_size=8,
        lr=3e-3,
        max_steps=8,
        eval_every=4,
        device="cpu",
        cfg=cfg,
        optimizer="adamw",
        weight_decay=0.01,
        seed=7,
    )
    train(out_dir=tmp_path / "full", **common)

    real_save = torch.save
    stopped = {"done": False}

    def stop_after_step_four(obj, path, *args, **kwargs):
        real_save(obj, path, *args, **kwargs)
        if (
            not stopped["done"]
            and isinstance(obj, dict)
            and obj.get("step") == 4
            and Path(path).name == "train_state.pt"
        ):
            stopped["done"] = True
            raise KeyboardInterrupt

    torch.save = stop_after_step_four
    try:
        with pytest.raises(KeyboardInterrupt):
            train(out_dir=tmp_path / "part", **common)
    finally:
        torch.save = real_save
    train(out_dir=tmp_path / "part", resume=True, **common)

    full, _, _ = load_model(tmp_path / "full" / "last", device="cpu", packed=False)
    resumed, _, meta = load_model(tmp_path / "part" / "last", device="cpu", packed=False)
    assert meta["step"] == 8
    for (n1, p1), (n2, p2) in zip(full.named_parameters(), resumed.named_parameters(), strict=True):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-5), n1
    state = torch.load(tmp_path / "part" / "train_state.pt", map_location="cpu", weights_only=False)
    assert state["step"] == 8
    metrics = (tmp_path / "part" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert any(json.loads(line).get("step") == 4 for line in metrics)
