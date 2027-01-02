from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from mini_embed.bundle import export_bundle, load_production_embedder
from mini_embed.checkpoint import average_checkpoints
from mini_embed.chunking import (
    CHUNK_POLICIES,
    POOL_SCORES,
    WINDOW_RADIUS,
    configure_chunking,
)
from mini_embed.config import MAX_LEN, VOCAB_SIZE, ModelConfig
from mini_embed.data import (
    backfill_train_chunks,
    backfill_train_chunks_broad,
    prepare_dataset,
    prepare_scale,
    read_jsonl,
)
from mini_embed.eval import run_eval, run_untrained_eval
from mini_embed.infer import Embedder, Index
from mini_embed.jepa_mix_train import train_jepa_mix
from mini_embed.log import get_logger, setup_logging
from mini_embed.pipeline import embed_query as pipeline_embed_query
from mini_embed.pipeline import index_note as pipeline_index_note
from mini_embed.pretrain import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MASK_RATIO,
    DEFAULT_VICREG_COV,
    DEFAULT_VICREG_VAR,
    pretrain,
    smoke_pretrain,
)
from mini_embed.train import VAL_BEIR_BLEND_DEFAULT, smoke_ternary, smoke_train, train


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
    if args.cmd == "pretrain":
        return args.out / "pretrain.log"
    if args.cmd == "eval":
        return args.out.with_suffix(".log")
    if args.cmd == "index":
        return args.out / "index.log"
    if args.cmd == "export":
        return Path(str(args.to) + ".export.log")
    return None


def _parse_dims(raw: str) -> list[int] | None:
    dims = [int(part) for part in raw.split(",") if part.strip()]
    return dims or None


def _add_chunk_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--chunk-policy",
        choices=list(CHUNK_POLICIES),
        default=None,
        help="sentence_window (default) or structural",
    )
    p.add_argument(
        "--window-radius",
        type=int,
        default=None,
        help=f"sentence_window neighbour radius (default {WINDOW_RADIUS})",
    )


def _apply_chunk_args(args: argparse.Namespace) -> None:
    if getattr(args, "chunk_policy", None) is None and getattr(args, "window_radius", None) is None:
        return
    configure_chunking(
        policy=getattr(args, "chunk_policy", None),
        window_radius=getattr(args, "window_radius", None),
    )


def _add_model_arch_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-sphere", action="store_true")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=1024)
    p.add_argument("--mixer", choices=["attn", "conv", "linear", "hash"], default="attn")
    p.add_argument("--n-loops", type=int, default=1)
    p.add_argument("--rel-pos", action="store_true")
    p.add_argument("--conv-stem", action="store_true")
    p.add_argument("--asymmetric", action="store_true")
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--matryoshka", action="store_true")
    p.add_argument(
        "--pool",
        choices=["mean", "cls", "max", "first_last", "attn"],
        default="mean",
    )
    p.add_argument("--rope", action="store_true", help="RoPE instead of learned positions")
    p.add_argument("--alibi", action="store_true", help="ALiBi attention biases (attn mixer)")
    p.add_argument("--swiglu", action="store_true")
    p.add_argument("--no-ffn", action="store_true")
    p.add_argument("--conv-kernel", type=int, default=3)
    p.add_argument("--qk-norm", action="store_true")


def _cfg_from_train_args(args: argparse.Namespace) -> ModelConfig:
    pos_kind = "learned"
    if args.rope:
        pos_kind = "rope"
    elif args.alibi:
        pos_kind = "alibi"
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
        pool=args.pool,
        pos_kind=pos_kind,
        swiglu=args.swiglu,
        no_ffn=args.no_ffn,
        conv_kernel=args.conv_kernel,
        qk_norm=args.qk_norm,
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
    _add_chunk_args(p_prep)

    p_scale = sub.add_parser(
        "prepare-scale",
        help="~4M pairs @256 for prod scale train (ROADMAP §Scale)",
        parents=[common],
    )
    p_scale.add_argument("--out", type=Path, default=Path("data/scale"))
    p_scale.add_argument("--max-articles", type=int, default=400_000)
    p_scale.add_argument("--tokenizer-samples", type=int, default=40_000)
    p_scale.add_argument("--seed", type=int, default=42)
    p_scale.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    _add_chunk_args(p_scale)

    p_train = sub.add_parser("train", help="contrastive training", parents=[common])
    p_train.add_argument("--data", type=Path, default=Path("data"))
    p_train.add_argument("--out", type=Path, default=Path("artifacts/float"))
    p_train.add_argument("--stage", choices=["float", "ternary"], default="float")
    p_train.add_argument("--init", type=Path, default=None)
    _add_model_arch_args(p_train)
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
    p_train.add_argument(
        "--train-sources",
        default=None,
        help="comma-separated pair sources (wikipedia,gooaq,…)",
    )
    p_train.add_argument(
        "--global-batch-size",
        type=int,
        default=None,
        help="GradCache: full contrastive batch (multiple of --batch-size)",
    )
    p_train.add_argument(
        "--cache-chunk-size",
        type=int,
        default=None,
        help="GradCache micro-batch (defaults to --batch-size)",
    )
    p_train.add_argument("--freeze-layers", type=int, default=0)
    p_train.add_argument("--freeze-until-step", type=int, default=None)
    p_train.add_argument(
        "--val-beir-blend",
        type=float,
        default=None,
        help="blend wiki val with BEIR ndcg for best ckpt (0=wiki only)",
    )
    p_train.add_argument("--val-beir-max-queries", type=int, default=32)
    p_train.add_argument(
        "--save-step-checkpoints",
        action="store_true",
        help="keep step-N dirs for checkpoint soups",
    )
    p_train.add_argument(
        "--resume",
        action="store_true",
        help="continue --out from last/ and train_state.pt",
    )

    p_backfill = sub.add_parser(
        "backfill-train-chunks",
        help="write train_chunks.jsonl for an existing data dir (re-streams Wikipedia)",
        parents=[common],
    )
    p_backfill.add_argument("--data", type=Path, default=Path("data"))
    p_backfill.add_argument("--max-articles", type=int, default=None)
    p_backfill.add_argument("--max-len", type=int, default=None)
    _add_chunk_args(p_backfill)

    p_backfill_b = sub.add_parser(
        "backfill-train-chunks-broad",
        help="wiki + passage chunks from gooaq/msmarco for JEPA",
        parents=[common],
    )
    p_backfill_b.add_argument("--data", type=Path, default=Path("data"))
    p_backfill_b.add_argument("--sources", default="wiki,gooaq,msmarco")
    p_backfill_b.add_argument("--out-name", default="train_chunks_broad.jsonl")
    p_backfill_b.add_argument("--max-gooaq", type=int, default=50_000)
    p_backfill_b.add_argument("--max-msmarco", type=int, default=50_000)
    _add_chunk_args(p_backfill_b)

    p_pre = sub.add_parser("pretrain", help="JEPA self-supervised pretrain", parents=[common])
    p_pre.add_argument("--data", type=Path, default=Path("data"))
    p_pre.add_argument("--out", type=Path, default=Path("artifacts/phase2/conv-w-sw/jepa"))
    p_pre.add_argument("--init", type=Path, default=None)
    _add_model_arch_args(p_pre)
    p_pre.add_argument("--epochs", type=int, default=1)
    p_pre.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="default 32 for 8GB VRAM on conv-w-sw",
    )
    p_pre.add_argument("--lr", type=float, default=3e-4)
    p_pre.add_argument("--max-steps", type=int, default=None)
    p_pre.add_argument("--eval-every", type=int, default=500)
    p_pre.add_argument("--seed", type=int, default=42)
    p_pre.add_argument("--device", default=None)
    p_pre.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    p_pre.add_argument("--weight-decay", type=float, default=0.01)
    p_pre.add_argument("--mask-ratio", type=float, default=DEFAULT_MASK_RATIO)
    p_pre.add_argument("--vicreg-weight", type=float, default=1.0)
    p_pre.add_argument("--vicreg-var", type=float, default=DEFAULT_VICREG_VAR)
    p_pre.add_argument("--vicreg-cov", type=float, default=DEFAULT_VICREG_COV)
    p_pre.add_argument("--val-queries", type=int, default=512)
    p_pre.add_argument("--chunks", type=Path, default=None, dest="chunks_path")
    p_pre.add_argument("--grad-accum-steps", type=int, default=1)
    p_pre.add_argument(
        "--anti-collapse",
        choices=["vicreg", "logdet", "sigreg", "barlow"],
        default="vicreg",
    )
    p_pre.add_argument("--collapse-proj-dim", type=int, default=64)
    p_pre.add_argument("--mask-style", choices=["span", "sentence"], default="span")
    p_pre.add_argument("--val-beir-blend", type=float, default=0.0)
    p_pre.add_argument("--val-beir-max-queries", type=int, default=32)

    p_mix = sub.add_parser(
        "train-jepa-mix",
        help="combined JEPA + contrastive (interleave-c)",
        parents=[common],
    )
    p_mix.add_argument("--data", type=Path, default=Path("data"))
    p_mix.add_argument("--out", type=Path, default=Path("artifacts/phase2/conv-w-sw/jepa-mix"))
    p_mix.add_argument("--init", type=Path, default=None)
    _add_model_arch_args(p_mix)
    p_mix.add_argument("--epochs", type=int, default=1)
    p_mix.add_argument("--jepa-batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p_mix.add_argument("--pair-batch-size", type=int, default=64)
    p_mix.add_argument("--lr", type=float, default=3e-4)
    p_mix.add_argument("--max-steps", type=int, default=None)
    p_mix.add_argument("--eval-every", type=int, default=500)
    p_mix.add_argument("--seed", type=int, default=42)
    p_mix.add_argument("--device", default=None)
    p_mix.add_argument("--temperature", type=float, default=0.05)
    p_mix.add_argument("--mask-ratio", type=float, default=DEFAULT_MASK_RATIO)
    p_mix.add_argument("--vicreg-weight", type=float, default=1.0)
    p_mix.add_argument("--contrastive-weight-max", type=float, default=1.0)
    p_mix.add_argument("--contrastive-warmup-steps", type=int, default=4000)
    p_mix.add_argument("--chunks", type=Path, default=None, dest="chunks_path")
    p_mix.add_argument("--train-sources", default=None)
    p_mix.add_argument("--val-queries", type=int, default=512)
    p_mix.add_argument("--val-beir-blend", type=float, default=0.0)

    p_avg = sub.add_parser("average-ckpt", help="mean weights of checkpoints (soup)")
    p_avg.add_argument("--from", dest="srcs", nargs="+", type=Path, required=True)
    p_avg.add_argument("--to", type=Path, required=True)

    p_smoke_j = sub.add_parser(
        "smoke-pretrain",
        help="short JEPA pretrain steps (needs train_chunks.jsonl)",
        parents=[common],
    )
    p_smoke_j.add_argument("--data", type=Path, default=Path("data"))
    p_smoke_j.add_argument("--device", default=None)
    p_smoke_j.add_argument("--steps", type=int, default=2)
    p_smoke_j.add_argument("--seed", type=int, default=0)
    _add_model_arch_args(p_smoke_j)

    p_smoke = sub.add_parser(
        "smoke-train",
        help="short train steps to verify architecture (GPU if available)",
        parents=[common],
    )
    p_smoke.add_argument("--data", type=Path, default=Path("data"))
    p_smoke.add_argument("--device", default=None)
    p_smoke.add_argument("--steps", type=int, default=2)
    p_smoke.add_argument("--queue-size", type=int, default=0)
    p_smoke.add_argument(
        "--init",
        type=Path,
        default=None,
        help="with --stage ternary: float parent ckpt",
    )
    p_smoke.add_argument("--stage", choices=["float", "ternary"], default="float")
    # Accepted so Phase 1 grid ${extra} can be forwarded; smoke ignores recipe knobs.
    p_smoke.add_argument("--temperature", type=float, default=None)
    p_smoke.add_argument("--batch-size", type=int, default=None)
    p_smoke.add_argument("--optimizer", choices=["adam", "adamw"], default=None)
    p_smoke.add_argument("--weight-decay", type=float, default=None)
    p_smoke.add_argument("--epochs", type=int, default=None)
    p_smoke.add_argument("--seed", type=int, default=None)
    _add_model_arch_args(p_smoke)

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
    p_eval.add_argument("--pool-score", choices=list(POOL_SCORES), default=None)
    _add_chunk_args(p_eval)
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
    p_index.add_argument("--pool-score", choices=list(POOL_SCORES), default="max")
    p_index.add_argument("--sparse-weight", type=float, default=0.0)
    p_index.add_argument("--binary-rescore", action="store_true")

    p_search = sub.add_parser("search", help="search an index", parents=[common])
    p_search.add_argument("--ckpt", type=Path, required=True)
    p_search.add_argument("--index", type=Path, required=True)
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--k", type=int, default=10)

    p_export = sub.add_parser(
        "export",
        help="copy checkpoint into a production model bundle directory",
        parents=[common],
    )
    p_export.add_argument("--from", dest="src", type=Path, required=True)
    p_export.add_argument("--to", type=Path, required=True)
    p_export.add_argument(
        "--model-id",
        default=None,
        help="friendly model_id written to bundle.json (e.g. flit-embed-v3)",
    )
    p_export.add_argument("--model-version", default=None)

    prod = argparse.ArgumentParser(add_help=False)
    prod.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="bundle directory (default: FLIT_EMBED_MODEL_DIR or ./model)",
    )
    prod.add_argument("--device", default="cpu")

    p_inote = sub.add_parser(
        "index-note",
        help="chunk a note and return dense embeddings JSON",
        parents=[common, prod],
    )
    p_inote.add_argument("--title", default="")
    p_inote.add_argument("--body", default="")
    p_inote.add_argument("--body-file", type=Path, default=None)
    p_inote.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help='note as JSON file with "title" and "body"',
    )
    _add_chunk_args(p_inote)

    p_eq = sub.add_parser(
        "embed-query",
        help="embed a search query JSON",
        parents=[common, prod],
    )
    p_eq.add_argument("--text", required=True)

    args = parser.parse_args(argv)
    setup_logging(level=args.log_level, log_file=_default_log_file(args))
    log = get_logger("cli")
    log.info("command=%s", args.cmd)
    flags = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    log.info("flags %s", json.dumps(flags, default=str, sort_keys=True))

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
    if args.cmd in {
        "prepare",
        "prepare-scale",
        "backfill-train-chunks",
        "backfill-train-chunks-broad",
        "index-note",
    }:
        _apply_chunk_args(args)

    if args.cmd == "prepare-scale":
        manifest = prepare_scale(
            out_dir=args.out,
            max_articles=args.max_articles,
            tokenizer_samples=args.tokenizer_samples,
            seed=args.seed,
            vocab_size=args.vocab_size,
        )
        print(json.dumps(manifest, indent=2))
        sys.stdout.flush()
        sys.stderr.flush()
        for handler in get_logger().handlers:
            handler.flush()
        os._exit(0)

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

    if args.cmd == "backfill-train-chunks":
        stats = backfill_train_chunks(
            args.data,
            max_articles=args.max_articles,
            max_len=args.max_len,
        )
        print(json.dumps(stats, indent=2))
        sys.stdout.flush()
        sys.stderr.flush()
        for handler in get_logger().handlers:
            handler.flush()
        os._exit(0)

    if args.cmd == "backfill-train-chunks-broad":
        stats = backfill_train_chunks_broad(
            args.data,
            sources=args.sources,
            out_name=args.out_name,
            max_gooaq=args.max_gooaq,
            max_msmarco=args.max_msmarco,
        )
        print(json.dumps(stats, indent=2))
        sys.stdout.flush()
        sys.stderr.flush()
        for handler in get_logger().handlers:
            handler.flush()
        os._exit(0)

    if args.cmd == "smoke-pretrain":
        smoke_pretrain(
            args.data,
            cfg=_cfg_from_train_args(args),
            sphere=not args.no_sphere,
            device=args.device,
            steps=args.steps,
            seed=args.seed,
        )
        print("smoke pretrain ok")
        return

    if args.cmd == "pretrain":
        path = pretrain(
            data_dir=args.data,
            out_dir=args.out,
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
            mask_ratio=args.mask_ratio,
            vicreg_weight=args.vicreg_weight,
            vicreg_var=args.vicreg_var,
            vicreg_cov=args.vicreg_cov,
            val_queries=args.val_queries,
            chunks_path=args.chunks_path,
            grad_accum_steps=args.grad_accum_steps,
            anti_collapse=args.anti_collapse,
            collapse_proj_dim=args.collapse_proj_dim,
            mask_style=args.mask_style,
            val_beir_blend=args.val_beir_blend,
            val_beir_max_queries=args.val_beir_max_queries,
        )
        log.info("saved pretrain checkpoint %s", path)
        print(f"saved {path}")
        return

    if args.cmd == "train-jepa-mix":
        path = train_jepa_mix(
            data_dir=args.data,
            out_dir=args.out,
            init=args.init,
            cfg=_cfg_from_train_args(args),
            sphere=not args.no_sphere,
            epochs=args.epochs,
            jepa_batch_size=args.jepa_batch_size,
            pair_batch_size=args.pair_batch_size,
            lr=args.lr,
            max_steps=args.max_steps,
            seed=args.seed,
            eval_every=args.eval_every,
            device=args.device,
            temperature=args.temperature,
            mask_ratio=args.mask_ratio,
            vicreg_weight=args.vicreg_weight,
            contrastive_weight_max=args.contrastive_weight_max,
            contrastive_warmup_steps=args.contrastive_warmup_steps,
            chunks_path=args.chunks_path,
            train_sources=args.train_sources,
            val_queries=args.val_queries,
            val_beir_blend=args.val_beir_blend,
        )
        log.info("saved jepa-mix %s", path)
        print(f"saved {path}")
        return

    if args.cmd == "average-ckpt":
        out = average_checkpoints(args.srcs, args.to)
        print(f"saved {out}")
        return

    if args.cmd == "smoke-train":
        if args.stage == "ternary":
            if args.init is None:
                raise SystemExit("smoke-train --stage ternary requires --init")
            smoke_ternary(args.data, args.init, device=args.device, steps=args.steps)
        else:
            smoke_train(
                args.data,
                cfg=_cfg_from_train_args(args),
                sphere=not args.no_sphere,
                device=args.device,
                steps=args.steps,
                queue_size=args.queue_size,
                batch_size=args.batch_size,
            )
        print("smoke ok")
        return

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
            train_sources=args.train_sources,
            global_batch_size=args.global_batch_size,
            cache_chunk_size=args.cache_chunk_size,
            freeze_layers=args.freeze_layers,
            freeze_until_step=args.freeze_until_step,
            val_beir_blend=(
                VAL_BEIR_BLEND_DEFAULT
                if args.val_beir_blend is None
                else args.val_beir_blend
            ),
            val_beir_max_queries=args.val_beir_max_queries,
            save_step_checkpoints=args.save_step_checkpoints,
            resume=args.resume,
        )
        log.info("saved checkpoint %s", path)
        print(f"saved {path}")
        return

    if args.cmd == "eval":
        beir = [x.strip() for x in args.beir.split(",") if x.strip()]
        eval_kwargs = {
            "index_dtype": args.index_dtype,
            "article_pool": args.article_pool,
            "pool_score": args.pool_score,
            "sparse_weight": args.sparse_weight,
            "binary_rescore": args.binary_rescore,
            "dims": _parse_dims(args.dims),
            "chunk_policy": args.chunk_policy,
            "window_radius": args.window_radius,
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
            pool_score=args.pool_score,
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

    if args.cmd == "export":
        path = export_bundle(
            args.src,
            args.to,
            model_id=args.model_id,
            model_version=args.model_version,
        )
        print(f"exported -> {path}")
        return

    if args.cmd in ("index-note", "embed-query"):
        embedder, model_dir = load_production_embedder(args.model_dir, device=args.device)
        if args.cmd == "index-note":
            title, body = args.title, args.body
            if args.json_path is not None:
                payload = json.loads(args.json_path.read_text(encoding="utf-8"))
                title = payload.get("title", title)
                body = payload.get("body", body)
            if args.body_file is not None:
                body = args.body_file.read_text(encoding="utf-8")
            out = pipeline_index_note(embedder, model_dir, title, body)
        else:
            out = pipeline_embed_query(embedder, model_dir, args.text)
        print(json.dumps(out, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
