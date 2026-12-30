from __future__ import annotations

import json
import math
import random
import subprocess
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from mini_embed.checkpoint import load_model, save_checkpoint
from mini_embed.config import MAX_LEN, ModelConfig, repo_root
from mini_embed.data import file_sha256, read_jsonl
from mini_embed.log import ensure_logging, get_logger
from mini_embed.model import DualEncoder, SphereEncoder, build_model, count_params, l2norm
from mini_embed.tokenizer import ByteBPE, pad_batch

log = get_logger("train")

# Ship recipe (Phase 1.1+): weight rare higher than title on val Wikipedia queries.
VAL_CHECKPOINT_TITLE_WEIGHT = 0.4
VAL_CHECKPOINT_RARE_WEIGHT = 0.6


def val_checkpoint_score(title_recall: float, rare_recall: float) -> float:
    return (
        VAL_CHECKPOINT_TITLE_WEIGHT * title_recall + VAL_CHECKPOINT_RARE_WEIGHT * rare_recall
    )


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer: ByteBPE, max_len: int):
        key_ids: dict[str, int] = {}
        self.pairs = []
        for row in rows:
            positive = row["positive"]
            if positive not in key_ids:
                key_ids[positive] = len(key_ids)
            self.pairs.append(
                (
                    tokenizer.encode(row["query"], max_len=max_len),
                    tokenizer.encode(positive, max_len=max_len),
                    key_ids[positive],
                )
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int], int]:
        return self.pairs[idx]


def collate(batch, max_len: int):
    queries, docs, pos_keys = zip(*batch, strict=True)
    q_ids, q_mask = pad_batch(list(queries), max_len=max_len)
    d_ids, d_mask = pad_batch(list(docs), max_len=max_len)
    return (
        torch.tensor(q_ids, dtype=torch.long),
        torch.tensor(q_mask, dtype=torch.long),
        torch.tensor(d_ids, dtype=torch.long),
        torch.tensor(d_mask, dtype=torch.long),
        torch.tensor(pos_keys, dtype=torch.long),
    )


def info_nce(
    q: torch.Tensor,
    d: torch.Tensor,
    temperature: float = 0.05,
    queue: torch.Tensor | None = None,
    pos_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    docs = d if queue is None or queue.numel() == 0 else torch.cat([d, queue], dim=0)
    logits = q @ docs.T / temperature
    if pos_keys is not None:
        batch = q.size(0)
        same = pos_keys[:, None] == pos_keys[None, :]
        eye = torch.eye(batch, dtype=torch.bool, device=q.device)
        logits = logits.clone()
        logits[:, :batch] = logits[:, :batch].masked_fill(
            same & ~eye, torch.finfo(logits.dtype).min
        )
    labels = torch.arange(q.size(0), device=q.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def matryoshka_nce(
    q: torch.Tensor,
    d: torch.Tensor,
    temperature: float = 0.05,
    queue: torch.Tensor | None = None,
    pos_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = info_nce(q, d, temperature, queue, pos_keys)
    n_terms = 1
    for dim in (64, 128):
        if q.size(1) <= dim:
            continue
        q_pref = l2norm(q[:, :dim])
        d_pref = l2norm(d[:, :dim])
        queue_pref = None if queue is None or queue.numel() == 0 else l2norm(queue[:, :dim])
        loss = loss + info_nce(q_pref, d_pref, temperature, queue_pref, pos_keys)
        n_terms += 1
    return loss / n_terms


class NegQueue:
    def __init__(self, size: int, dim: int, device: str):
        self.size = max(size, 0)
        self.buf = torch.zeros(self.size, dim, device=device)
        self.ptr = 0
        self.filled = 0

    def get(self) -> torch.Tensor | None:
        if self.filled == 0:
            return None
        return self.buf[: self.filled]

    def enqueue(self, docs: torch.Tensor) -> None:
        if self.size == 0:
            return
        docs = docs.detach()
        n = docs.size(0)
        if n >= self.size:
            self.buf.copy_(docs[-self.size :])
            self.ptr = 0
            self.filled = self.size
            return
        end = self.ptr + n
        if end <= self.size:
            self.buf[self.ptr : end] = docs
        else:
            first = self.size - self.ptr
            self.buf[self.ptr :] = docs[:first]
            self.buf[: n - first] = docs[first:]
        self.ptr = (self.ptr + n) % self.size
        self.filled = min(self.size, self.filled + n)


def git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root(),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _assert_grad_devices(model: torch.nn.Module) -> None:
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        if param.grad.device != param.device:
            raise RuntimeError(
                f"gradient device mismatch on {name}: "
                f"param={param.device} grad={param.grad.device}"
            )


def smoke_train(
    data_dir: Path,
    cfg: ModelConfig | None = None,
    *,
    sphere: bool = True,
    device: str | None = None,
    steps: int = 2,
    seed: int = 0,
    queue_size: int = 0,
) -> None:
    """Few forward/backward/optimizer steps; catches device/arch bugs before long runs."""
    ensure_logging()
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not (data_dir / "tokenizer.json").is_file():
        raise FileNotFoundError(f"missing tokenizer in {data_dir}")
    tokenizer = ByteBPE.load(data_dir / "tokenizer.json")
    cfg = cfg or ModelConfig(sphere=sphere, ternary=False)
    cfg.sphere = sphere
    cfg.vocab_size = tokenizer.vocab_size
    cfg.max_len = _data_max_len(data_dir)
    model = build_model(cfg)
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    queue = NegQueue(queue_size, cfg.dim, device)
    sparse_queue = NegQueue(queue_size, cfg.vocab_size, device) if cfg.sparse else None
    bsz = 4
    seq = min(cfg.max_len, 48)
    nce = matryoshka_nce if cfg.matryoshka else info_nce
    vocab_hi = max(tokenizer.vocab_size - 1, 2)
    log.info(
        "smoke device=%s mixer=%s asymmetric=%s sparse=%s max_len=%s steps=%s queue=%s",
        device,
        cfg.mixer,
        cfg.asymmetric,
        cfg.sparse,
        cfg.max_len,
        steps,
        queue_size,
    )
    for _ in range(max(steps, 1)):
        ids = torch.randint(1, vocab_hi, (bsz, seq), device=device)
        mask = torch.ones(bsz, seq, device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        queued = queue.get()
        if cfg.sparse:
            q, q_sparse = model.encode_sparse(ids, mask, role="query")
            d, d_sparse = model.encode_sparse(ids, mask, role="doc")
            queued_sparse = None if sparse_queue is None else sparse_queue.get()
            loss = nce(q, d, 0.05, queued, None) + info_nce(
                q_sparse, d_sparse, 0.05, queued_sparse, None
            )
        else:
            q = model(ids, mask, role="query")
            d = model(ids, mask, role="doc")
            loss = nce(q, d, 0.05, queued, None)
        if not torch.isfinite(loss):
            raise RuntimeError(f"smoke loss not finite: {loss.item()}")
        loss.backward()
        _assert_grad_devices(model)
        opt.step()
        queue.enqueue(d)
        if sparse_queue is not None:
            sparse_queue.enqueue(d_sparse)
    log.info("smoke ok params=%s", count_params(model))


def smoke_ternary(
    data_dir: Path,
    init: Path,
    *,
    device: str | None = None,
    steps: int = 2,
    seed: int = 0,
) -> None:
    """Few QAT steps after float init."""
    ensure_logging()
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    log.info("smoke ternary init=%s device=%s steps=%s", init, device, steps)
    model, _tokenizer, _meta = load_model(init, device="cpu", packed=False)
    _assert_init_compatible(model.cfg, None, data_dir)
    model.set_ternary(True)
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    cfg = model.cfg
    bsz = 4
    seq = min(cfg.max_len, 48)
    vocab_hi = max(cfg.vocab_size - 1, 2)
    for _ in range(max(steps, 1)):
        ids = torch.randint(1, vocab_hi, (bsz, seq), device=device)
        mask = torch.ones(bsz, seq, device=device, dtype=torch.long)
        opt.zero_grad(set_to_none=True)
        q = model(ids, mask, role="query")
        d = model(ids, mask, role="doc")
        loss = info_nce(q, d, 0.05, None, None)
        loss.backward()
        _assert_grad_devices(model)
        opt.step()
    log.info("smoke ternary ok")


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _data_manifest(data_dir: Path) -> dict:
    manifest = data_dir / "manifest.json"
    if not manifest.exists():
        return {}
    return json.loads(manifest.read_text(encoding="utf-8"))


def _data_max_len(data_dir: Path) -> int:
    return int(_data_manifest(data_dir).get("max_len") or MAX_LEN)


_INIT_ARCH_KEYS = (
    "dim",
    "n_layers",
    "n_heads",
    "ffn_dim",
    "sphere",
    "mixer",
    "n_loops",
    "rel_pos",
    "conv_stem",
    "asymmetric",
    "sparse",
    "matryoshka",
    "pool",
    "pos_kind",
    "swiglu",
    "no_ffn",
    "conv_kernel",
    "qk_norm",
)


def _assert_init_compatible(
    ckpt_cfg: ModelConfig, cli_cfg: ModelConfig | None, data_dir: Path
) -> None:
    manifest_len = _data_manifest(data_dir).get("max_len")
    if manifest_len is not None and ckpt_cfg.max_len != int(manifest_len):
        raise ValueError(
            f"init checkpoint max_len={ckpt_cfg.max_len} does not match data max_len={manifest_len}"
        )
    if cli_cfg is None:
        return
    mismatches = [
        f"{key}: cli={getattr(cli_cfg, key)!r} ckpt={getattr(ckpt_cfg, key)!r}"
        for key in _INIT_ARCH_KEYS
        if getattr(cli_cfg, key) != getattr(ckpt_cfg, key)
    ]
    if mismatches:
        raise ValueError("init checkpoint architecture mismatch: " + "; ".join(mismatches))


def train(
    data_dir: Path,
    out_dir: Path,
    stage: str = "float",
    init: Path | None = None,
    sphere: bool = True,
    epochs: int = 1,
    batch_size: int = 64,
    lr: float = 3e-4,
    max_steps: int | None = None,
    seed: int = 42,
    eval_every: int = 500,
    device: str | None = None,
    cfg: ModelConfig | None = None,
    optimizer: str = "adam",
    weight_decay: float = 0.0,
    temperature: float = 0.05,
    queue_size: int = 0,
    val_queries: int = 512,
    extra_pairs: Path | None = None,
) -> Path:
    ensure_logging()
    generator = seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = ByteBPE.load(data_dir / "tokenizer.json")
    train_rows = read_jsonl(data_dir / "pairs_train.jsonl")
    val_rows = read_jsonl(data_dir / "pairs_val.jsonl")
    if extra_pairs is not None:
        extra_rows = read_jsonl(extra_pairs)
        train_rows.extend(extra_rows)
        log.info("added extra pairs n=%s from %s", len(extra_rows), extra_pairs)
    if not train_rows:
        raise RuntimeError(f"no training pairs in {data_dir}")

    data_max_len = _data_max_len(data_dir)
    if init is not None:
        log.info("loading init checkpoint %s", init)
        model, tokenizer, _ = load_model(init, device="cpu", packed=False)
        _assert_init_compatible(model.cfg, cfg, data_dir)
        cfg = model.cfg
    else:
        cfg = cfg or ModelConfig(sphere=sphere, ternary=False)
        cfg.sphere = sphere
        cfg.vocab_size = tokenizer.vocab_size
        cfg.max_len = data_max_len
        model = build_model(cfg)

    if stage == "ternary":
        model.set_ternary(True)
        lr = min(lr, 1e-4)
        log.info("ternary QAT enabled; lr capped at %.2e", lr)
    elif stage != "float":
        raise ValueError("stage must be 'float' or 'ternary'")

    model.to(device)
    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("optimizer must be 'adam' or 'adamw'")
    log.info("pretokenizing train pairs n=%s", len(train_rows))
    train_loader = DataLoader(
        PairDataset(train_rows, tokenizer, cfg.max_len),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, cfg.max_len),
        drop_last=len(train_rows) >= batch_size,
        generator=generator,
        pin_memory=device == "cuda",
    )
    val_cache = _load_val_cache(
        data_dir, tokenizer, val_rows, cfg.max_len, max_queries=val_queries, seed=seed
    )
    steps_per_epoch = max(len(train_loader), 1)
    if max_steps is None and stage == "ternary":
        max_steps = max(steps_per_epoch // 4, 1)
        log.info("ternary default max_steps=%s", max_steps)
    total_steps = max_steps or (epochs * steps_per_epoch)
    warmup = min(100, max(total_steps // 10, 1))
    eval_every = max(eval_every, 1)
    queue = NegQueue(queue_size, cfg.dim, device)
    sparse_queue = NegQueue(queue_size, cfg.vocab_size, device) if cfg.sparse else None

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = _run_manifest(
        data_dir=data_dir,
        stage=stage,
        init=init,
        sphere=cfg.sphere,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_steps=total_steps,
        seed=seed,
        eval_every=eval_every,
        device=device,
        cfg=cfg,
        train_pairs=len(train_rows),
        val_pairs=len(val_rows),
        optimizer=optimizer,
        weight_decay=weight_decay,
        temperature=temperature,
        queue_size=queue_size,
        val_queries=val_queries,
        extra_pairs=str(extra_pairs) if extra_pairs else None,
    )
    manifest["params"] = count_params(model)
    (out_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best_recall = -1.0
    best_rare_recall = -1.0
    best_val_score = -1.0
    best_path = out_dir / "best"
    step = 0
    model.train()
    log.info(
        "start stage=%s device=%s params=%s train_pairs=%s val_pairs=%s "
        "batch=%s steps=%s lr=%.2e sphere=%s ternary=%s seed=%s eval_every=%s "
        "optimizer=%s queue=%s mixer=%s",
        stage,
        device,
        count_params(model),
        len(train_rows),
        len(val_rows),
        batch_size,
        total_steps,
        lr,
        cfg.sphere,
        cfg.ternary,
        seed,
        eval_every,
        optimizer,
        queue_size,
        cfg.mixer,
    )

    nce = matryoshka_nce if cfg.matryoshka else info_nce
    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            q_ids, q_mask, d_ids, d_mask, pos_keys = [
                t.to(device, non_blocking=device == "cuda") for t in batch
            ]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                queued = queue.get()
                if cfg.sparse:
                    q, q_sparse = model.encode_sparse(q_ids, q_mask, role="query")
                    d, d_sparse = model.encode_sparse(d_ids, d_mask, role="doc")
                    queued_sparse = None if sparse_queue is None else sparse_queue.get()
                    loss = nce(q, d, temperature, queued, pos_keys) + info_nce(
                        q_sparse, d_sparse, temperature, queued_sparse, pos_keys
                    )
                else:
                    q = model(q_ids, q_mask, role="query")
                    d = model(d_ids, d_mask, role="doc")
                    loss = nce(q, d, temperature, queued, pos_keys)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            queue.enqueue(d)
            if sparse_queue is not None:
                sparse_queue.enqueue(d_sparse)
            mem_gb = None
            if step % 50 == 0:
                mem = ""
                if device == "cuda":
                    mem_gb = torch.cuda.max_memory_allocated() / 1e9
                    mem = f" gpu_mem_gb={mem_gb:.2f}"
                log.info("step=%s loss=%.4f lr=%.2e%s", step, loss.item(), lr_at(step), mem)
                _append_metrics(
                    metrics_path,
                    {
                        "step": step,
                        "loss": float(loss.item()),
                        "lr": lr_at(step),
                        "gpu_mem_gb": mem_gb,
                    },
                )
            step += 1
            if step % eval_every == 0 or step == total_steps:
                recall, rare = validation_recall(
                    model,
                    tokenizer,
                    data_dir,
                    val_rows,
                    cfg.max_len,
                    device,
                    cache=val_cache,
                    max_queries=val_queries,
                )
                val_score = val_checkpoint_score(recall, rare)
                log.info(
                    "val_recall@10=%.4f rare_recall@10=%.4f val_score=%.4f step=%s",
                    recall,
                    rare,
                    val_score,
                    step,
                )
                _append_metrics(
                    metrics_path,
                    {
                        "step": step,
                        "val_recall@10": recall,
                        "rare_recall@10": rare,
                        "val_checkpoint_score": val_score,
                    },
                )
                if val_score >= best_val_score:
                    best_recall = recall
                    best_rare_recall = rare
                    best_val_score = val_score
                    save_checkpoint(
                        best_path,
                        model,
                        tokenizer,
                        extra={
                            "stage": stage,
                            "val_recall@10": recall,
                            "rare_recall@10": rare,
                            "val_checkpoint_score": val_score,
                            "step": step,
                            "seed": seed,
                        },
                    )
                    log.info(
                        "saved best checkpoint %s val_score=%.4f title=%.4f rare=%.4f",
                        best_path,
                        val_score,
                        recall,
                        rare,
                    )
                model.train()

    last_path = out_dir / "last"
    save_checkpoint(
        last_path,
        model,
        tokenizer,
        extra={
            "stage": stage,
            "val_recall@10": best_recall,
            "rare_recall@10": best_rare_recall,
            "val_checkpoint_score": best_val_score,
            "step": step,
            "seed": seed,
        },
    )
    stats = {
        "best_recall@10": best_recall,
        "best_rare_recall@10": best_rare_recall,
        "best_val_checkpoint_score": best_val_score,
        "val_checkpoint_title_weight": VAL_CHECKPOINT_TITLE_WEIGHT,
        "val_checkpoint_rare_weight": VAL_CHECKPOINT_RARE_WEIGHT,
        "steps": step,
        "params": count_params(model),
        "seed": seed,
    }
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    manifest["best_recall@10"] = best_recall
    manifest["best_rare_recall@10"] = best_rare_recall
    manifest["best_val_checkpoint_score"] = best_val_score
    manifest["steps"] = step
    (out_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("finished steps=%s best_recall@10=%.4f last=%s", step, best_recall, last_path)
    return best_path if best_path.exists() else last_path


def _load_val_cache(
    data_dir: Path,
    tokenizer: ByteBPE,
    val_rows: list[dict],
    max_len: int,
    max_queries: int = 512,
    seed: int = 42,
) -> dict:
    eval_path = data_dir / "wiki_eval_val.jsonl"
    chunks_path = data_dir / "val_chunks.jsonl"
    wiki_like = (data_dir / "wiki_eval.jsonl").exists() or (data_dir / "test_chunks.jsonl").exists()
    if wiki_like and not (eval_path.exists() and chunks_path.exists()):
        raise RuntimeError(
            f"wikipedia data in {data_dir} is missing wiki_eval_val.jsonl or val_chunks.jsonl"
        )
    if eval_path.exists() and chunks_path.exists():
        rows = read_jsonl(eval_path)
        rng = random.Random(seed)
        queries = [row for row in rows if row.get("kind") == "title"]
        rare = [row for row in rows if row.get("kind") == "rare"]
        rng.shuffle(queries)
        rng.shuffle(rare)
        queries = queries[:max_queries]
        rare = rare[:max_queries]
        chunks = read_jsonl(chunks_path)
        if queries and chunks:
            cache = {
                "kind": "corpus",
                "query_ids": [tokenizer.encode(r["query"], max_len=max_len) for r in queries],
                "chunk_ids": [tokenizer.encode(c["text"], max_len=max_len) for c in chunks],
                "relevant": [set(r["relevant_ids"]) for r in queries],
                "chunk_ids_str": [c["id"] for c in chunks],
            }
            if rare:
                cache["rare_query_ids"] = [
                    tokenizer.encode(r["query"], max_len=max_len) for r in rare
                ]
                cache["rare_relevant"] = [set(r["relevant_ids"]) for r in rare]
            return cache
        if wiki_like:
            raise RuntimeError(f"wikipedia val files in {data_dir} have no title queries or chunks")
    return {
        "kind": "pairs",
        "query_ids": [tokenizer.encode(r["query"], max_len=max_len) for r in val_rows],
        "doc_ids": [tokenizer.encode(r["positive"], max_len=max_len) for r in val_rows],
    }


def validation_recall(
    model: SphereEncoder | DualEncoder,
    tokenizer: ByteBPE,
    data_dir: Path,
    val_rows: list[dict],
    max_len: int,
    device: str,
    k: int = 10,
    max_queries: int = 512,
    cache: dict | None = None,
) -> tuple[float, float]:
    if cache is None:
        cache = _load_val_cache(data_dir, tokenizer, val_rows, max_len, max_queries=max_queries)
    if cache["kind"] == "corpus":
        title = corpus_recall(
            model,
            tokenizer,
            [],
            [],
            max_len,
            device,
            k=k,
            query_ids=cache["query_ids"],
            chunk_ids=cache["chunk_ids"],
            relevant=cache["relevant"],
            chunk_id_str=cache["chunk_ids_str"],
        )
        rare = 0.0
        if cache.get("rare_query_ids"):
            rare = corpus_recall(
                model,
                tokenizer,
                [],
                [],
                max_len,
                device,
                k=k,
                query_ids=cache["rare_query_ids"],
                chunk_ids=cache["chunk_ids"],
                relevant=cache["rare_relevant"],
                chunk_id_str=cache["chunk_ids_str"],
            )
        return title, rare
    pair = pair_recall(
        model,
        tokenizer,
        val_rows,
        max_len,
        device,
        k=k,
        query_ids=cache["query_ids"],
        doc_ids=cache["doc_ids"],
    )
    return pair, 0.0


@torch.no_grad()
def corpus_recall(
    model: SphereEncoder | DualEncoder,
    tokenizer: ByteBPE,
    queries: list[dict],
    chunks: list[dict],
    max_len: int,
    device: str,
    k: int = 10,
    query_ids: list[list[int]] | None = None,
    chunk_ids: list[list[int]] | None = None,
    relevant: list[set] | None = None,
    chunk_id_str: list[str] | None = None,
) -> float:
    if query_ids is None:
        if not queries or not chunks:
            return 0.0
        query_ids = [tokenizer.encode(r["query"], max_len=max_len) for r in queries]
        chunk_ids = [tokenizer.encode(c["text"], max_len=max_len) for c in chunks]
        relevant = [set(r["relevant_ids"]) for r in queries]
        chunk_id_str = [c["id"] for c in chunks]
    if not query_ids or not chunk_ids:
        return 0.0
    model.eval()
    q = _encode_id_batches(model, query_ids, max_len, device, role="query")
    d = _encode_id_batches(model, chunk_ids, max_len, device, role="doc")
    scores = q @ d.T
    topk = min(k, scores.size(1))
    nn_idx = scores.topk(topk, dim=1).indices
    hits = 0
    for i, rel in enumerate(relevant or []):
        ranked = [chunk_id_str[j] for j in nn_idx[i].tolist()]
        if rel.intersection(ranked):
            hits += 1
    return hits / len(query_ids)


@torch.no_grad()
def pair_recall(
    model: SphereEncoder | DualEncoder,
    tokenizer: ByteBPE,
    rows: list[dict],
    max_len: int,
    device: str,
    k: int = 10,
    query_ids: list[list[int]] | None = None,
    doc_ids: list[list[int]] | None = None,
) -> float:
    if query_ids is None:
        if not rows:
            return 0.0
        query_ids = [tokenizer.encode(r["query"], max_len=max_len) for r in rows]
        doc_ids = [tokenizer.encode(r["positive"], max_len=max_len) for r in rows]
    if not query_ids:
        return 0.0
    model.eval()
    q = _encode_id_batches(model, query_ids, max_len, device, role="query")
    d = _encode_id_batches(model, doc_ids or [], max_len, device, role="doc")
    scores = q @ d.T
    hits = 0
    topk = min(k, scores.size(1))
    nn_idx = scores.topk(topk, dim=1).indices
    for i in range(scores.size(0)):
        if i in nn_idx[i].tolist():
            hits += 1
    return hits / scores.size(0)


def _encode_texts(
    model, tokenizer, texts, max_len, device, batch_size: int = 64, role: str = "doc"
):
    ids = [tokenizer.encode(t, max_len=max_len) for t in texts]
    return _encode_id_batches(model, ids, max_len, device, batch_size=batch_size, role=role)


def _encode_id_batches(model, seqs, max_len, device, batch_size: int = 64, role: str = "doc"):
    vecs = []
    for i in range(0, len(seqs), batch_size):
        ids, mask = pad_batch(seqs[i : i + batch_size], max_len=max_len)
        input_ids = torch.tensor(ids, dtype=torch.long, device=device)
        pad_mask = torch.tensor(mask, dtype=torch.long, device=device)
        vecs.append(model(input_ids, pad_mask, role=role).float().cpu())
    return torch.cat(vecs, dim=0)


def save_untrained(
    data_dir: Path,
    out_dir: Path,
    sphere: bool = True,
    seed: int = 42,
    cfg: ModelConfig | None = None,
) -> Path:
    seed_everything(seed)
    tokenizer = ByteBPE.load(data_dir / "tokenizer.json")
    manifest = _data_manifest(data_dir)
    cfg = cfg or ModelConfig(sphere=sphere, ternary=False)
    cfg.sphere = sphere
    cfg.vocab_size = int(manifest.get("vocab_size") or tokenizer.vocab_size)
    cfg.max_len = int(manifest.get("max_len") or cfg.max_len)
    model = build_model(cfg)
    save_checkpoint(out_dir, model, tokenizer, extra={"stage": "untrained", "seed": seed})
    return out_dir


def _append_metrics(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _run_manifest(**kwargs) -> dict:
    data_dir: Path = kwargs["data_dir"]
    data_manifest = data_dir / "manifest.json"
    payload = {
        "git_commit": git_commit(),
        "stage": kwargs["stage"],
        "init": str(kwargs["init"]) if kwargs["init"] else None,
        "sphere": kwargs["sphere"],
        "epochs": kwargs["epochs"],
        "batch_size": kwargs["batch_size"],
        "lr": kwargs["lr"],
        "max_steps": kwargs["max_steps"],
        "seed": kwargs["seed"],
        "eval_every": kwargs["eval_every"],
        "device": kwargs["device"],
        "config": kwargs["cfg"].to_dict(),
        "train_pairs": kwargs["train_pairs"],
        "val_pairs": kwargs["val_pairs"],
        "optimizer": kwargs.get("optimizer", "adam"),
        "weight_decay": kwargs.get("weight_decay", 0.0),
        "temperature": kwargs.get("temperature", 0.05),
        "queue_size": kwargs.get("queue_size", 0),
        "val_queries": kwargs.get("val_queries", 512),
        "extra_pairs": kwargs.get("extra_pairs"),
        "data_manifest_sha256": file_sha256(data_manifest) if data_manifest.exists() else None,
    }
    return payload
