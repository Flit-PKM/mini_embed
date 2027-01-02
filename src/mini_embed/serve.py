"""Production CLI shipped inside an export bundle: index-note and embed-query."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mini_embed.bundle import load_production_embedder
from mini_embed.chunking import CHUNK_POLICIES, WINDOW_RADIUS, configure_chunking
from mini_embed.log import setup_logging
from mini_embed.pipeline import embed_query, index_note


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="embed")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    shared.add_argument("--model-dir", type=Path, default=None)
    shared.add_argument("--device", default="cpu")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_note = sub.add_parser(
        "index-note",
        help="chunk a note and return embeddings JSON",
        parents=[shared],
    )
    p_note.add_argument("--title", default="")
    p_note.add_argument("--body", default="")
    p_note.add_argument("--chunk-policy", choices=list(CHUNK_POLICIES), default=None)
    p_note.add_argument("--window-radius", type=int, default=None, help=f"default {WINDOW_RADIUS}")

    p_query = sub.add_parser(
        "embed-query",
        help="embed a query and return JSON",
        parents=[shared],
    )
    p_query.add_argument("--text", required=True)

    args = parser.parse_args(argv)
    setup_logging(level=args.log_level)
    embedder, model_dir = load_production_embedder(args.model_dir, device=args.device)
    if args.cmd == "index-note":
        if args.chunk_policy is not None or args.window_radius is not None:
            configure_chunking(policy=args.chunk_policy, window_radius=args.window_radius)
        out = index_note(embedder, model_dir, args.title, args.body)
    else:
        out = embed_query(embedder, model_dir, args.text)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
