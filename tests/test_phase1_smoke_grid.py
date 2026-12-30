import json
from pathlib import Path

import pytest

from mini_embed.cli import main
from mini_embed.phase1_grid import arch_argv_for_smoke, load_phase1_entries
from mini_embed.smoke_cli import cfg_from_arch_argv
from mini_embed.tokenizer import train_bpe
from mini_embed.train import smoke_ternary, smoke_train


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
    for name in ("pairs_train.jsonl", "pairs_val.jsonl"):
        with (tmp / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")


@pytest.fixture
def toy_data(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_toy_data(data_dir)
    (data_dir / "manifest.json").write_text(
        json.dumps({"max_len": 32, "counts": {"train_pairs": 32}}),
        encoding="utf-8",
    )
    return data_dir


@pytest.mark.parametrize("name,extra", load_phase1_entries())
def test_phase1_grid_arch_smoke_cpu(name: str, extra: str, toy_data: Path) -> None:
    del name
    argv = arch_argv_for_smoke(extra)
    cfg, sphere, queue_size = cfg_from_arch_argv(argv)
    smoke_train(
        toy_data,
        cfg=cfg,
        sphere=sphere,
        device="cpu",
        steps=1,
        queue_size=queue_size,
    )


def test_smoke_train_cli_accepts_recipe_flags(capsys, toy_data: Path) -> None:
    main(
        [
            "smoke-train",
            "--data",
            str(toy_data),
            "--temperature",
            "0.07",
            "--batch-size",
            "256",
            "--log-level",
            "ERROR",
            "--device",
            "cpu",
            "--steps",
            "1",
        ]
    )
    assert "smoke ok" in capsys.readouterr().out


def test_phase1_entries_match_shell_file() -> None:
    names = {n for n, _ in load_phase1_entries()}
    assert "relpos" in names
    assert "float-queue" in names
    assert len(names) >= 25


def test_smoke_ternary_on_toy(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_toy_data(data_dir)
    (data_dir / "manifest.json").write_text(json.dumps({"max_len": 32}), encoding="utf-8")
    import torch

    from mini_embed.config import ModelConfig
    from mini_embed.train import train

    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = train(
        data_dir=data_dir,
        out_dir=tmp_path / "float",
        stage="float",
        epochs=1,
        batch_size=16,
        max_steps=4,
        device=device,
        cfg=cfg,
    )
    smoke_ternary(data_dir, ckpt, device="cpu", steps=1)