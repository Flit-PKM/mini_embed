#!/usr/bin/env -S uv run python
"""Print accuracy ranking from eval JSON (see mini_embed.metrics)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from mini_embed.metrics import harness_key, metrics_from_eval_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path, help="eval JSON files")
    parser.add_argument(
        "--same-harness-only",
        action="store_true",
        help="skip files whose harness differs from the first file",
    )
    args = parser.parse_args()
    rows: list[tuple[str, dict]] = []
    ref_harness: str | None = None
    for path in args.paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        hk = harness_key(report)
        if ref_harness is None:
            ref_harness = hk
        elif args.same_harness_only and hk != ref_harness:
            print(f"skip {path.name} harness={hk}")
            continue
        elif hk != ref_harness:
            print(f"warning: {path.name} harness={hk} (first was {ref_harness})")
        rows.append((path.stem.replace("-eval", ""), metrics_from_eval_report(report)))
    rows.sort(key=lambda x: -float(x[1]["accuracy"]))
    for i, (name, m) in enumerate(rows, 1):
        ship = m.get("ship_bytes")
        ship_s = f"{ship / 1e6:.1f}M" if ship else "—"
        enc = m.get("encode_p50_ms")
        enc_s = f"{enc:.2f}" if enc is not None else "—"
        print(
            f"{i:2} {name:24} acc={m['accuracy']:.3f} cross={m['cross_topic']:.3f} "
            f"title={m['title']:.3f} rare={m['rare']:.3f} "
            f"sci={m['sci']:.3f} nfc={m['nfc']:.3f} enc={enc_s} ship={ship_s}"
        )


if __name__ == "__main__":
    main()