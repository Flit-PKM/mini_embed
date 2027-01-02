#!/usr/bin/env python3
"""Topic-direction probe: same-title vs cross-title chunk cosine (JEPA screen logs)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from mini_embed.checkpoint import load_model
from mini_embed.data import read_jsonl
from mini_embed.pretrain import collapse_stats as _collapse_stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    model, tok, _ = load_model(args.ckpt, device="cpu")
    chunks = read_jsonl(args.data / "val_chunks.jsonl")
    if not chunks:
        chunks = read_jsonl(args.data / "train_chunks.jsonl")
    rng = random.Random(args.seed)
    rng.shuffle(chunks)
    chunks = chunks[: args.n]

    import torch

    vecs = []
    titles = []
    device = "cpu"
    model.to(device)
    model.eval()
    with torch.no_grad():
        for row in chunks:
            text = row.get("text") or ""
            title = (row.get("title") or row.get("article") or "unknown").strip()
            ids = tok.encode(text, max_len=model.cfg.max_len)
            from mini_embed.tokenizer import pad_batch

            qids, mask = pad_batch([ids], max_len=model.cfg.max_len)
            pad = torch.tensor(mask, dtype=torch.long)
            v = model(torch.tensor(qids), pad, role="doc").float().numpy()[0]
            vecs.append(v)
            titles.append(title)

    vecs = np.stack(vecs)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-8)
    cos = vecs @ vecs.T
    same, diff = [], []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            if titles[i] == titles[j]:
                same.append(float(cos[i, j]))
            else:
                diff.append(float(cos[i, j]))
    z = torch.tensor(vecs)
    stats = _collapse_stats(z)
    top_var = float(np.var(vecs, axis=0).max())
    report = {
        "n_chunks": len(chunks),
        "mean_cos_same_title": float(np.mean(same)) if same else None,
        "mean_cos_diff_title": float(np.mean(diff)) if diff else None,
        "top_dim_variance": top_var,
        **stats,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()