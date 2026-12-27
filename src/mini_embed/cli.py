from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from mini_embed.config import MAX_LEN, VOCAB_SIZE, ModelConfig
from mini_embed.data import prepare_dataset, read_jsonl
from mini_embed.eval import run_eval, run_untrained_eval
from mini_embed.infer import Embedder, Index
from mini_embed.log import get_logger, setup_logging
from mini_embed.train import train


def _train_out(args: argparse.Namespace) -> Path:
    if args.stage == "ternary" and args.out == Path("artifacts/float"):
        return Path("artifacts/ternary")
    if args.no_sphere and args.out == Path("artifacts/float"):
        return Path("artifacts/float-nosphere")
    return args.out


def _default_log_file(args: argparse.Namespace) -> Path | None:
    if args.log_file is not None:
        return args.log_file
    if args.cmd == "prepare":
        return args.out / "prepare.log"
    if args.cmd == "train":
        return _train_out(args) / "train.log"
    if args.cmd == "eval":
        return args.out.with_suffix(".log")
    if args.cmd == "index":
        return args.out / "index.log"
    return None


def _parse_dims(raw: str) -> list[int] | None:
    dims = [int(part) for part in raw.split(",") if part.strip()]
    return dims or None


def _cfg_from_train_args(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=args.ffn_dim,
        sphere=not args.no_sphere,
        mixer=args.mixer,
        n_loops=args.n_loops,
        rel_pos=args.rel_pos,
        conv_stem=args.conv_stem,
        asymmetric=args.asymmetric,
        sparse=args.sparse,
        matryoshka=args.matryoshka,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mini-embed")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="stderr/file log level",
    )
    common.add_argument("--log-file", type=Path, default=None, help="optional log file path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser(
        "prepare", help="download data, train tokenizer, write pairs", parents=[common]
    )
    p_prep.add_argument("--out", type=Path, default=Path("data"))
    p_prep.add_argument("--max-articles", type=int, default=100_000)
    p_prep.add_argument("--tokenizer-samples", type=int, default=20_000)
    p_prep.add_argument("--skip-supervised", action="store_true")
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--rare-pairs", action=argparse.BooleanOptionalAction, default=True)
    p_prep.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    p_prep.add_argument("--max-len", type=int, default=MAX_LEN)

    p_train = sub.add_parser("train", help="contrastive training", parents=[common])
    p_train.add_argument("--data", type=Path, default=Path("data"))
    p_train.add_argument("--out", type=Path, default=Path("artifacts/float"))
    p_train.add_argument("--stage", choices=["float", "ternary"], default="float")
    p_train.add_argument("--init", type=Path, default=None)
    p_train.add_argument("--no-sphere", action="store_true")
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=3e-4)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--eval-every", type=int, default=500)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", default=None)
    p_train.add_argument("--optimizer", choices=["adam", "adamw"], default="adam")
    p_train.add_argument("--weight-decay", type=float, default=0.0)
    p_train.add_argument("--temperature", type=float, default=0.05)
    p_train.add_argument("--queue-size", type=int, default=0)
    p_train.add_argument("--val-queries", type=int, default=512)
    p_train.add_argument("--extra-pairs", type=Path, default=None)
    p_train.add_argument("--dim", type=int, default=256)
    p_train.add_argument("--n-layers", type=int, default=4)
    p_train.add_argument("--n-heads", type=int, default=4)
    p_train.add_argument("--ffn-dim", type=int, default=1024)
    p_train.add_argument("--mixer", choices=["attn", "conv", "linear", "hash"], default="attn")
    p_train.add_argument("--n-loops", type=int, default=1)
    p_train.add_argument("--rel-pos", action="store_true")
    p_train.add_argument("--conv-stem", action="store_true")
    p_train.add_argument("--asymmetric", action="store_true")
    p_train.add_argument("--sparse", action="store_true")
    p_train.add_argument("--matryoshka", action="store_true")

    p_eval = sub.add_parser("eval", help="retrieval and latency eval", parents=[common])
    p_eval.add_argument("--ckpt", type=Path, default=None)
    p_eval.add_argument("--untrained", action="store_true")
    p_eval.add_argument("--no-sphere", action="store_true")
    p_eval.add_argument("--data", type=Path, default=Path("data"))
    p_eval.add_argument("--beir", default="")
    p_eval.add_argument("--out", type=Path, default=Path("artifacts/eval.json"))
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument(
        "--device",
        default=None,
        help="accuracy encode device; default cuda if available else cpu",
    )
    p_eval.add_argument("--index-dtype", choices=["float32", "int8", "binary"], default="float32")
    p_eval.add_argument("--article-pool", action="store_true")
    p_eval.add_argument("--sparse-weight", type=float, default=0.0)
    p_eval.add_argument("--binary-rescore", action="store_true")
    p_eval.add_argument("--dims", default="", help="comma-separated Matryoshka prefix dims")

    p_enc = sub.add_parser("encode", help="encode one text", parents=[common])
    p_enc.add_argument("--ckpt", type=Path, required=True)
    p_enc.add_argument("--text", required=True)

    p_index = sub.add_parser("index", help="build a dense index", parents=[common])
    p_index.add_argument("--ckpt", type=Path, required=True)
    p_index.add_argument("--chunks", type=Path, required=True)
    p_index.add_argument("--out", type=Path, required=True)
    p_index.add_argument("--index-dtype", choices=["float32", "int8", "binary"], default="float32")
    p_index.add_argument("--article-pool", action="store_true")
    p_index.add_argument("--sparse-weight", type=float, default=0.0)
    p_index.add_argument("--binary-rescore", action="store_true")

    p_search = sub.add_parser("search", help="search an index", parents=[common])
    p_search.add_argument("--ckpt", type=Path, required=True)
    p_search.add_argument("--index", type=Path, required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--k", type=int, default=10)

    args = parser.parse_args(argv)
    setup_logging(level=args.log_level, log_file=_default_log_file(args))
    log = get_logger("cli")
    log.info("command=%s", args.cmd)

    try:
        _run(args, log)
    except KeyboardInterrupt:
        log.warning("interrupted")
        for handler in get_logger().handlers:
            handler.flush()
        raise SystemExit(130) from None
    except Exception:
        log.exception("command failed: %s", args.cmd)
        raise


def _run(args: argparse.Namespace, log) -> None:
    if args.cmd == "prepare":
        manifest = prepare_dataset(
            out_dir=args.out,
            max_articles=args.max_articles,
            tokenizer_samples=args.tokenizer_samples,
            skip_supervised=args.skip_supervised,
            seed=args.seed,
            rare_pairs=args.rare_pairs,
            vocab_size=args.vocab_size,
            max_len=args.max_len,
        )
        print(json.dumps(manifest, indent=2))
        # Hugging Face streaming iterators can crash the interpreter at shutdown.
        sys.stdout.flush()
        sys.stderr.flush()
        for handler in get_logger().handlers:
            handler.flush()
        os._exit(0)

    if args.cmd == "train":
        out = _train_out(args)
        path = train(
            data_dir=args.data,
            out_dir=out,
            stage=args.stage,
            init=args.init,
            sphere=not args.no_sphere,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_steps=args.max_steps,
            seed=args.seed,
            eval_every=args.eval_every,
            device=args.device,
            cfg=_cfg_from_train_args(args),
            optimizer=args.optimizer,
            weight_decay=args.weight_decay,
            temperature=args.temperature,
            queue_size=args.queue_size,
            val_queries=args.val_queries,
            extra_pairs=args.extra_pairs,
        )
        log.info("saved checkpoint %s", path)
        print(f"saved {path}")
        return

    if args.cmd == "eval":
        beir = [x.strip() for x in args.beir.split(",") if x.strip()]
        eval_kwargs = {
            "index_dtype": args.index_dtype,
            "article_pool": args.article_pool,
            "sparse_weight": args.sparse_weight,
            "binary_rescore": args.binary_rescore,
            "dims": _parse_dims(args.dims),
        }
        if args.untrained:
            report = run_untrained_eval(
                args.data,
                Path("artifacts/untrained"),
                beir=beir or None,
                out_path=args.out,
                sphere=not args.no_sphere,
                seed=args.seed,
                device=args.device,
                **eval_kwargs,
            )
        else:
            if args.ckpt is None:
                raise SystemExit("eval requires --ckpt or --untrained")
            report = run_eval(
                args.ckpt,
                args.data,
                beir=beir or None,
                out_path=args.out,
                device=args.device,
                **eval_kwargs,
            )
        print(json.dumps(report, indent=2))
        return

    if args.cmd == "encode":
        embedder = Embedder.load(args.ckpt, device="cpu")
        vec = embedder.encode([args.text])[0]
        print(json.dumps({"dim": int(vec.shape[0]), "norm": float((vec**2).sum() ** 0.5)}))
        return

    if args.cmd == "index":
        embedder = Embedder.load(args.ckpt, device="cpu")
        chunks = read_jsonl(args.chunks)
        log.info("indexing %s chunks from %s", len(chunks), args.chunks)
        index = Index.build(
            embedder,
            chunks,
            index_dtype=args.index_dtype,
            article_pool=args.article_pool,
            sparse_weight=args.sparse_weight,
            binary_rescore=args.binary_rescore,
        )
        index.save(args.out)
        print(f"indexed {len(chunks)} chunks -> {args.out}")
        return

    if args.cmd == "search":
        embedder = Embedder.load(args.ckpt, device="cpu")
        index = Index.load(args.index)
        log.info("search k=%s index=%s n=%s", args.k, args.index, len(index.chunks))
        hits = index.search_text(embedder, args.query, k=args.k)
        print(json.dumps(hits, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
