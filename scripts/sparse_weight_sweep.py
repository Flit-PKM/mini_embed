#!/usr/bin/env -S uv run python
"""Sweep sparse hybrid weight on val Wikipedia metrics."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", default="0.2,0.25,0.3,0.35,0.4")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/sparse-weight-sweep"))
    args = parser.parse_args()
    weights = [float(w.strip()) for w in args.weights.split(",") if w.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    best_w, best_rare = -1.0, -1.0
    rows = []
    for w in weights:
        out = args.out_dir / f"val-weight-{w}.json"
        subprocess.run(
            [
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
            ],
            check=True,
            cwd=root,
        )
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