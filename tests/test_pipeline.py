import json
from pathlib import Path

import pytest
import torch

from mini_embed.bundle import export_bundle, validate_model_dir
from mini_embed.chunking import chunk_note_texts, compose_note_text
from mini_embed.cli import main
from mini_embed.config import ModelConfig
from mini_embed.pipeline import embed_query, index_note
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


def test_compose_note_text():
    assert compose_note_text("T", "B") == "T\n\nB"
    assert compose_note_text("T", "") == "T"
    assert compose_note_text("", "B") == "B"


def test_chunk_note_texts_single_window(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_toy_data(data_dir)
    from mini_embed.tokenizer import ByteBPE

    tok = ByteBPE.load(data_dir / "tokenizer.json")
    texts = chunk_note_texts("Hello", "short body", tok, max_len=64)
    assert len(texts) == 1
    assert "Hello" in texts[0]


@pytest.fixture
def tiny_bundle(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_toy_data(data_dir)
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=2, n_heads=4, ffn_dim=64, max_len=32)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = train(
        data_dir=data_dir,
        out_dir=tmp_path / "run",
        stage="float",
        epochs=1,
        batch_size=16,
        lr=3e-3,
        max_steps=20,
        device=device,
        cfg=cfg,
    )
    bundle = export_bundle(
        ckpt,
        tmp_path / "model",
        model_id="flit-embed-test",
        model_version="0",
    )
    validate_model_dir(bundle)
    return bundle


def test_index_note_and_embed_query(tiny_bundle: Path):
    from mini_embed.bundle import load_production_embedder

    embedder, model_dir = load_production_embedder(tiny_bundle, device="cpu")
    note = index_note(embedder, model_dir, "My title", "body text about something")
    assert note["model_id"] == "flit-embed-test"
    assert note["dimension"] == 32
    assert note["metric"] == "cosine"
    assert note["normalized"] is True
    assert note["chunks"]
    assert note["chunks"][0]["ordinal"] == 0
    emb = note["chunks"][0]["embedding"]
    assert len(emb) == 32
    norm = sum(x * x for x in emb) ** 0.5
    assert abs(norm - 1.0) < 1e-4

    q = embed_query(embedder, model_dir, "search phrase")
    assert q["model_id"] == "flit-embed-test"
    assert len(q["embedding"]) == 32


def test_cli_index_note_json(capsys, tiny_bundle: Path):
    note_path = tiny_bundle.parent / "note.json"
    note_path.write_text(
        json.dumps({"title": "CLI", "body": "from json"}),
        encoding="utf-8",
    )
    main(
        [
            "index-note",
            "--model-dir",
            str(tiny_bundle),
            "--json",
            str(note_path),
            "--log-level",
            "ERROR",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert out["chunks"] and out["chunks"][0]["text"]


def test_smoke_train_relpos_cuda():
    from pathlib import Path

    import torch

    from mini_embed.config import ModelConfig
    from mini_embed.train import smoke_train

    if not torch.cuda.is_available():
        pytest.skip("cuda required")
    data = Path("data")
    if not (data / "tokenizer.json").is_file():
        pytest.skip("data/ not prepared")
    smoke_train(
        data,
        cfg=ModelConfig(rel_pos=True),
        device="cuda",
        steps=2,
    )


def test_cli_embed_query(capsys, tiny_bundle: Path):
    main(
        [
            "embed-query",
            "--model-dir",
            str(tiny_bundle),
            "--text",
            "hello",
            "--log-level",
            "ERROR",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert "embedding" in out