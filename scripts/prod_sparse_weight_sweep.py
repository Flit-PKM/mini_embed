#!/usr/bin/env -S uv run python
"""Sweep sparse-weight on prod-hybrid val chunks; prints best weight for PRODUCTION.md."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=Path("artifacts/prod-hybrid/best"))
    parser.add_argument("--data", type=Path, default=Path("data/prod-len256"))
    parser.add_argument("--weights", default="0.2,0.25,0.3,0.35,0.4")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/prod-hybrid-weight-sweep"))
    args = parser.parse_args()
    weights = [float(w.strip()) for w in args.weights.split(",") if w.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_w, best_rare = -1.0, -1.0
    rows = []
    for w in weights:
        out = args.out_dir / f"val-weight-{w}.json"
        cmd = [
            sys.executable,
            "-m",
            "mini_embed",
            "eval",
            "--ckpt",
            str(args.ckpt),
            "--data",
            str(args.data),
            "--sparse-weight",
            str(w),
            "--out",
            str(out),
        ]
        subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1])
        report = json.loads(out.read_text(encoding="utf-8"))
        title = report["wikipedia"]["title"]["recall@10"]
        rare = report["wikipedia"]["rare"]["recall@10"]
        rows.append({"weight": w, "title": title, "rare": rare, "path": str(out)})
        if rare > best_rare:
            best_rare, best_w = rare, w
    summary = {"best_weight": best_w, "best_rare_recall@10": best_rare, "sweep": rows}
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()