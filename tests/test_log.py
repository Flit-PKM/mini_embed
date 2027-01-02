import json
import logging
from pathlib import Path

from mini_embed.config import ModelConfig
from mini_embed.log import get_logger, setup_logging
from mini_embed.tokenizer import train_bpe
from mini_embed.train import train


def test_setup_logging_writes_file(tmp_path: Path):
    log_file = tmp_path / "run.log"
    setup_logging(level="INFO", log_file=log_file)
    get_logger("test").info("hello-log")
    for handler in get_logger().handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "hello-log" in text
    assert "INFO" in text
    assert "mini_embed.test" in text


def test_train_emits_step_logs(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    texts = []
    rows = []
    for i in range(8):
        query = f"topic {i} uniquephrase{i}"
        positive = f"document about topic {i} uniquephrase{i} details"
        rows.append({"query": query, "positive": positive, "source": "toy"})
        texts.extend([query, positive])
    tok = train_bpe(texts, vocab_size=512)
    tok.save(data_dir / "tokenizer.json")
    with (data_dir / "pairs_train.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    with (data_dir / "pairs_val.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    log_file = tmp_path / "train.log"
    setup_logging(level="INFO", log_file=log_file)
    cfg = ModelConfig(vocab_size=512, dim=32, n_layers=1, n_heads=4, ffn_dim=64, max_len=32)
    train(
        data_dir=data_dir,
        out_dir=tmp_path / "run",
        stage="float",
        epochs=1,
        batch_size=8,
        lr=3e-3,
        max_steps=2,
        device="cpu",
        cfg=cfg,
    )
    for handler in get_logger().handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "start stage=float" in text
    assert "train flags" in text
    assert "step=0" in text
    assert "val_recall@10=" in text
    assert "saved checkpoint" in text
    logging.getLogger("mini_embed").handlers.clear()


def test_bm25_wikipedia_logs_query_progress(tmp_path: Path):
    from mini_embed.eval import bm25_wikipedia

    log_file = tmp_path / "bm25.log"
    setup_logging(level="INFO", log_file=log_file)
    chunks = [{"id": f"{i}:0", "text": f"topic {i} document"} for i in range(4)]
    queries = [
        {"query": "topic 0", "relevant_ids": ["0:0"], "kind": "title"},
        {"query": "topic 1", "relevant_ids": ["1:0"], "kind": "title"},
    ]
    bm25_wikipedia(chunks, queries, k=2)
    for handler in get_logger().handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "bm25 index build" in text
    assert "bm25 wiki queries 2/2" in text
    logging.getLogger("mini_embed").handlers.clear()
