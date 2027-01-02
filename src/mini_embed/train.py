from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import subprocess
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from mini_embed.checkpoint import load_model, save_checkpoint
from mini_embed.config import MAX_LEN, ModelConfig, repo_root
from mini_embed.data import file_sha256, read_jsonl
from mini_embed.log import ensure_logging, get_logger, log_progress
from mini_embed.model import DualEncoder, SphereEncoder, build_model, count_params, l2norm
from mini_embed.tokenizer import ByteBPE, pad_batch

log = get_logger("train")

# Ship recipe (Phase 1.1+): weight rare higher than title on val Wikipedia queries.
VAL_CHECKPOINT_TITLE_WEIGHT = 0.4
VAL_CHECKPOINT_RARE_WEIGHT = 0.6
VAL_BEIR_BLEND_DEFAULT = 0.0
VAL_BEIR_DATASETS = ("scifact", "nfcorpus")
VAL_BEIR_MAX_QUERIES = 32
VAL_BEIR_SEED = 4242


def val_checkpoint_score(title_recall: float, rare_recall: float) -> float:
    return (
        VAL_CHECKPOINT_TITLE_WEIGHT * title_recall + VAL_CHECKPOINT_RARE_WEIGHT * rare_recall
    )


def blended_val_score(
    wiki_score: float, beir_ndcg: float | None, beir_blend: float
) -> float:
    if beir_blend <= 0.0 or beir_ndcg is None:
        return wiki_score
    return (1.0 - beir_blend) * wiki_score + beir_blend * beir_ndcg


def filter_pairs_by_source(rows: list[dict], patterns: str | None) -> list[dict]:
    if not patterns or not patterns.strip():
        return rows
    tokens = [p.strip() for p in patterns.split(",") if p.strip()]

    def matches(source: str) -> bool:
        for pat in tokens:
            if pat.endswith("*"):
                if source.startswith(pat[:-1]):
                    return True
            elif source == pat or source.startswith(f"{pat}-"):
                return True
        return False

    return [r for r in rows if matches(str(r.get("source") or ""))]


def set_frozen_layers(model: SphereEncoder, freeze_layers: int) -> None:
    if freeze_layers <= 0:
        return
    frozen = 0
    if hasattr(model, "stem"):
        for p in model.stem.parameters():
            p.requires_grad = False
        frozen += 1
    for i, block in enumerate(model.blocks):
        if i < freeze_layers:
            for p in block.parameters():
                p.requires_grad = False
            frozen += 1
    log.info("freeze_layers=%s (stem counts as one when present)", freeze_layers)


def apply_freeze_schedule(
    model: SphereEncoder, freeze_layers: int, step: int, freeze_until_step: int | None
) -> None:
    if freeze_layers <= 0:
        return
    if freeze_until_step is not None and step >= freeze_until_step:
        for p in model.parameters():
            p.requires_grad = True
        return
    set_frozen_layers(model, freeze_layers)


def beir_val_ndcg_mean(
    model: SphereEncoder,
    tokenizer: ByteBPE,
    data_dir: Path,
    device: str,
    *,
    max_queries: int = VAL_BEIR_MAX_QUERIES,
    seed: int = VAL_BEIR_SEED,
) -> float:
    from mini_embed.eval import eval_beir
    from mini_embed.infer import Embedder

    # BEIR index build is large; keep checkpoint blend off GPU during train (8GB VRAM).
    beir_device = "cpu" if device == "cuda" else device
    was_cuda = device == "cuda" and next(model.parameters()).is_cuda
    if was_cuda and beir_device == "cpu":
        model.to("cpu")
    try:
        embedder = Embedder(model, tokenizer, {"model_id": "val-select"}, device=beir_device)
        scores: list[float] = []
        for name in VAL_BEIR_DATASETS:
            result, _ = eval_beir(
                embedder,
                name,
                data_dir=data_dir,
                k=10,
                max_queries=max_queries,
                max_queries_seed=seed,
            )
            scores.append(float(result["ndcg@10"]))
        return sum(scores) / max(len(scores), 1)
    finally:
        if was_cuda:
            model.to(device)
            if device == "cuda":
                torch.cuda.empty_cache()


def pair_group_key(row: dict) -> str:
    """Stable group label: `group`, then `group_id`, then `article`, else positive hash."""
    for field in ("group", "group_id", "article"):
        value = row.get(field)
        if value is not None and str(value) != "":
            return str(value)
    digest = hashlib.sha256(str(row["positive"]).encode("utf-8")).hexdigest()
    return f"pos:{digest}"


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer: ByteBPE, max_len: int):
        key_ids: dict[str, int] = {}
        self.pairs = []
        n_rows = len(rows)
        for i, row in enumerate(rows, start=1):
            positive = row["positive"]
            group = pair_group_key(row)
            if group not in key_ids:
                key_ids[group] = len(key_ids)
            self.pairs.append(
                (
                    tokenizer.encode(row["query"], max_len=max_len),
                    tokenizer.encode(positive, max_len=max_len),
                    key_ids[group],
                )
            )
            log_progress(log, i, n_rows, 50000, "pretokenize pairs")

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


def count_masked_false_negatives(
    pos_keys: torch.Tensor | None,
    queue_keys: torch.Tensor | None = None,
) -> int:
    if pos_keys is None:
        return 0
    batch = pos_keys.size(0)
    same = pos_keys[:, None] == pos_keys[None, :]
    eye = torch.eye(batch, dtype=torch.bool, device=pos_keys.device)
    n_masked = int((same & ~eye).sum().item())
    if queue_keys is not None and queue_keys.numel() > 0:
        n_masked += int((pos_keys[:, None] == queue_keys[None, :]).sum().item())
    return n_masked


def mask_false_negative_logits(
    logits: torch.Tensor,
    pos_keys: torch.Tensor,
    batch: int,
    queue_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    fill = torch.finfo(logits.dtype).min
    same = pos_keys[:, None] == pos_keys[None, :]
    eye = torch.eye(batch, dtype=torch.bool, device=logits.device)
    logits = logits.clone()
    logits[:, :batch] = logits[:, :batch].masked_fill(same & ~eye, fill)
    if queue_keys is not None and queue_keys.numel() > 0:
        queued_same = pos_keys[:, None] == queue_keys[None, :]
        logits[:, batch:] = logits[:, batch:].masked_fill(queued_same, fill)
    return logits


def info_nce(
    q: torch.Tensor,
    d: torch.Tensor,
    temperature: float = 0.05,
    queue: torch.Tensor | None = None,
    pos_keys: torch.Tensor | None = None,
    queue_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    has_queue = queue is not None and queue.numel() > 0
    docs = torch.cat([d, queue], dim=0) if has_queue else d
    logits = q @ docs.T / temperature
    if pos_keys is not None:
        logits = mask_false_negative_logits(
            logits,
            pos_keys,
            q.size(0),
            queue_keys if has_queue else None,
        )
    labels = torch.arange(q.size(0), device=q.device)
    return torch.nn.functional.cross_entropy(logits, labels)


def _model_amp_enabled(model: torch.nn.Module) -> bool:
    try:
        return next(model.parameters()).is_cuda
    except StopIteration:
        return False


def _encode_pair_micro(
    model: SphereEncoder | DualEncoder, micro: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    q_ids, q_mask, d_ids, d_mask, _ = micro
    q = model(q_ids, q_mask, role="query")
    d = model(d_ids, d_mask, role="doc")
    return q, d


def _backward_loss(loss: torch.Tensor, scaler: torch.amp.GradScaler | None) -> None:
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()


def gradcache_nce_step(
    model: SphereEncoder | DualEncoder,
    micro_batches: list[tuple[torch.Tensor, ...]],
    temperature: float,
    pos_keys: torch.Tensor,
    nce_fn,
    cfg: ModelConfig,
    queue: torch.Tensor | None = None,
    queue_keys: torch.Tensor | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GradCache InfoNCE (Gao et al.): cache embeddings, backward the full loss, replay.

    Returns the detached loss and the concatenated document embeddings for the queue.
    Parameter gradients are filled in by this call; do not backward the returned loss.
    """
    if cfg.sparse:
        raise NotImplementedError("GradCache with --sparse is not supported yet")
    if not micro_batches:
        raise ValueError("GradCache needs at least one micro-batch")

    amp = _model_amp_enabled(model)
    rng_states: list[dict] = []
    q_parts: list[torch.Tensor] = []
    d_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for micro in micro_batches:
            rng_states.append(_rng_state())
            with torch.amp.autocast("cuda", enabled=amp):
                q, d = _encode_pair_micro(model, micro)
            q_parts.append(q)
            d_parts.append(d)
    q_full = torch.cat(q_parts, dim=0).detach().requires_grad_(True)
    d_full = torch.cat(d_parts, dim=0).detach().requires_grad_(True)
    queue_const = None if queue is None else queue.detach()
    loss = nce_fn(q_full, d_full, temperature, queue_const, pos_keys, queue_keys)
    _backward_loss(loss, scaler)
    q_grads = q_full.grad.detach()
    d_grads = d_full.grad.detach()

    offset = 0
    for micro, rng_state in zip(micro_batches, rng_states, strict=True):
        _restore_rng(rng_state)
        with torch.amp.autocast("cuda", enabled=amp):
            q, d = _encode_pair_micro(model, micro)
        b = q.size(0)
        surrogate = (q.float() * q_grads[offset : offset + b].float()).sum() + (
            d.float() * d_grads[offset : offset + b].float()
        ).sum()
        surrogate.backward()
        offset += b
    return loss.detach(), torch.cat(d_parts, dim=0).detach()


def matryoshka_nce(
    q: torch.Tensor,
    d: torch.Tensor,
    temperature: float = 0.05,
    queue: torch.Tensor | None = None,
    pos_keys: torch.Tensor | None = None,
    queue_keys: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = info_nce(q, d, temperature, queue, pos_keys, queue_keys)
    n_terms = 1
    for dim in (64, 128):
        if q.size(1) <= dim:
            continue
        q_pref = l2norm(q[:, :dim])
        d_pref = l2norm(d[:, :dim])
        queue_pref = None if queue is None or queue.numel() == 0 else l2norm(queue[:, :dim])
        loss = loss + info_nce(q_pref, d_pref, temperature, queue_pref, pos_keys, queue_keys)
        n_terms += 1
    return loss / n_terms


class NegQueue:
    def __init__(self, size: int, dim: int, device: str):
        self.size = max(size, 0)
        self.buf = torch.zeros(self.size, dim, device=device)
        self.keys = torch.full((self.size,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    def get(self) -> torch.Tensor | None:
        if self.filled == 0:
            return None
        return self.buf[: self.filled]

    def get_keys(self) -> torch.Tensor | None:
        if self.filled == 0:
            return None
        return self.keys[: self.filled]

    def _ring_assign(self, buf: torch.Tensor, values: torch.Tensor) -> None:
        n = values.size(0)
        if n >= self.size:
            buf.copy_(values[-self.size :])
            return
        end = self.ptr + n
        if end <= self.size:
            buf[self.ptr : end] = values
        else:
            first = self.size - self.ptr
            buf[self.ptr :] = values[:first]
            buf[: n - first] = values[first:]

    def enqueue(self, docs: torch.Tensor, keys: torch.Tensor | None = None) -> None:
        if self.size == 0:
            return
        docs = docs.detach()
        n = docs.size(0)
        if keys is None:
            keys = torch.full((n,), -1, dtype=torch.long, device=docs.device)
        else:
            keys = keys.detach().to(device=self.keys.device, dtype=torch.long)
        self._ring_assign(self.buf, docs)
        self._ring_assign(self.keys, keys)
        if n >= self.size:
            self.ptr = 0
            self.filled = self.size
            return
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
    batch_size: int | None = None,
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
    bsz = 4 if batch_size is None else max(int(batch_size), 1)
    seq = cfg.max_len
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
        queued_keys = queue.get_keys()
        if cfg.sparse:
            q, q_sparse = model.encode_sparse(ids, mask, role="query")
            d, d_sparse = model.encode_sparse(ids, mask, role="doc")
            queued_sparse = None if sparse_queue is None else sparse_queue.get()
            queued_sparse_keys = None if sparse_queue is None else sparse_queue.get_keys()
            loss = nce(q, d, 0.05, queued, None, queued_keys) + info_nce(
                q_sparse, d_sparse, 0.05, queued_sparse, None, queued_sparse_keys
            )
        else:
            q = model(ids, mask, role="query")
            d = model(ids, mask, role="doc")
            loss = nce(q, d, 0.05, queued, None, queued_keys)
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


def _rng_state() -> dict:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _queue_state(queue: NegQueue | None) -> dict | None:
    if queue is None:
        return None
    return {
        "buf": queue.buf.detach().cpu(),
        "keys": queue.keys.detach().cpu(),
        "ptr": queue.ptr,
        "filled": queue.filled,
    }


def _load_queue(queue: NegQueue | None, state: dict | None) -> None:
    if queue is None or not state:
        return
    queue.buf.copy_(state["buf"].to(device=queue.buf.device, dtype=queue.buf.dtype))
    if state.get("keys") is not None:
        queue.keys.copy_(state["keys"].to(device=queue.keys.device, dtype=queue.keys.dtype))
    else:
        queue.keys.fill_(-1)
    queue.ptr = int(state["ptr"])
    queue.filled = int(state["filled"])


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
    train_sources: str | None = None,
    global_batch_size: int | None = None,
    cache_chunk_size: int | None = None,
    freeze_layers: int = 0,
    freeze_until_step: int | None = None,
    val_beir_blend: float = VAL_BEIR_BLEND_DEFAULT,
    val_beir_max_queries: int = VAL_BEIR_MAX_QUERIES,
    save_step_checkpoints: bool = False,
    resume: bool = False,
) -> Path:
    ensure_logging()
    generator = seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = ByteBPE.load(data_dir / "tokenizer.json")
    log.info(
        "train flags data=%s out=%s stage=%s init=%s resume=%s epochs=%s batch=%s "
        "lr=%s max_steps=%s seed=%s eval_every=%s optimizer=%s weight_decay=%s "
        "temperature=%s queue=%s val_queries=%s train_sources=%s global_batch=%s "
        "cache_chunk=%s freeze_layers=%s freeze_until=%s val_beir_blend=%s "
        "save_step_checkpoints=%s",
        data_dir,
        out_dir,
        stage,
        init,
        resume,
        epochs,
        batch_size,
        lr,
        max_steps,
        seed,
        eval_every,
        optimizer,
        weight_decay,
        temperature,
        queue_size,
        val_queries,
        train_sources,
        global_batch_size,
        cache_chunk_size,
        freeze_layers,
        freeze_until_step,
        val_beir_blend,
        save_step_checkpoints,
    )
    train_rows = filter_pairs_by_source(
        read_jsonl(data_dir / "pairs_train.jsonl"), train_sources
    )
    val_rows = read_jsonl(data_dir / "pairs_val.jsonl")
    log.info("loaded pairs train=%s val=%s tokenizer=%s", len(train_rows), len(val_rows), data_dir)
    if extra_pairs is not None:
        extra_rows = read_jsonl(extra_pairs)
        train_rows.extend(extra_rows)
        log.info("added extra pairs n=%s from %s", len(extra_rows), extra_pairs)
    if not train_rows:
        raise RuntimeError(f"no training pairs in {data_dir}")

    data_max_len = _data_max_len(data_dir)
    last_path = out_dir / "last"
    state_path = out_dir / "train_state.pt"
    if resume and init is not None:
        raise ValueError("pass --resume or --init, not both")
    if resume:
        if not state_path.is_file() or not (last_path / "weights.pt").is_file():
            raise FileNotFoundError(
                f"resume needs {state_path} and {last_path}/weights.pt "
                "(runs started before resume support cannot restore optimizer state)"
            )
        log.info("resuming from %s", last_path)
        model, tokenizer, _ = load_model(last_path, device="cpu", packed=False)
        _assert_init_compatible(model.cfg, cfg, data_dir)
        cfg = model.cfg
    elif init is not None:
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
    micro_bsz = cache_chunk_size or batch_size
    global_bsz = global_batch_size or batch_size
    if global_bsz < micro_bsz or global_bsz % micro_bsz != 0:
        raise ValueError("global_batch_size must be a multiple of cache_chunk_size/batch-size")
    gradcache = global_bsz > micro_bsz
    if gradcache:
        log.info("gradcache global_batch=%s micro_batch=%s", global_bsz, micro_bsz)
    if freeze_layers > 0:
        apply_freeze_schedule(model, freeze_layers, 0, freeze_until_step)
    if optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("optimizer must be 'adam' or 'adamw'")
    log.info("pretokenizing train pairs n=%s max_len=%s", len(train_rows), cfg.max_len)
    train_loader = DataLoader(
        PairDataset(train_rows, tokenizer, cfg.max_len),
        batch_size=micro_bsz,
        shuffle=True,
        collate_fn=lambda b: collate(b, cfg.max_len),
        drop_last=len(train_rows) >= global_bsz,
        generator=generator,
        pin_memory=device == "cuda",
    )
    log.info("pretokenize done pairs=%s", len(train_loader.dataset))
    log.info("loading val cache data=%s max_queries=%s", data_dir, val_queries)
    val_cache = _load_val_cache(
        data_dir, tokenizer, val_rows, cfg.max_len, max_queries=val_queries, seed=seed
    )
    log.info(
        "val cache kind=%s queries=%s chunks=%s",
        val_cache.get("kind"),
        len(val_cache.get("query_ids") or []),
        len(val_cache.get("chunk_ids") or val_cache.get("doc_ids") or []),
    )
    micro_per_step = max(global_bsz // micro_bsz, 1)
    steps_per_epoch = max(len(train_loader) // micro_per_step, 1)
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
        train_sources=train_sources,
        global_batch_size=global_bsz,
        cache_chunk_size=micro_bsz,
        freeze_layers=freeze_layers,
        freeze_until_step=freeze_until_step,
        val_beir_blend=val_beir_blend,
    )
    manifest["params"] = count_params(model)
    (out_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("wrote run manifest %s", out_dir / "run.json")
    metrics_path = out_dir / "metrics.jsonl"
    if not resume:
        metrics_path.write_text("", encoding="utf-8")
    elif not metrics_path.exists():
        metrics_path.write_text("", encoding="utf-8")

    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best_recall = -1.0
    best_rare_recall = -1.0
    best_val_score = -1.0
    best_path = out_dir / "best"
    recent_step_ckpts: list[Path] = []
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
    pending_micro: list[tuple[torch.Tensor, ...]] = []

    def persist_resume() -> None:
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
        torch.save(
            {
                "step": step,
                "total_steps": total_steps,
                "best_recall": best_recall,
                "best_rare_recall": best_rare_recall,
                "best_val_score": best_val_score,
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": _rng_state(),
                "queue": _queue_state(queue),
                "sparse_queue": _queue_state(sparse_queue),
                "pending_micro": [
                    tuple(t.detach().cpu() for t in micro) for micro in pending_micro
                ],
            },
            state_path,
        )
        log.info("saved resume state step=%s path=%s", step, state_path)

    loader_iter = None

    def next_micro():
        nonlocal loader_iter
        while True:
            if loader_iter is None:
                loader_iter = iter(train_loader)
            try:
                return next(loader_iter)
            except StopIteration:
                loader_iter = None

    if resume:
        blob = torch.load(state_path, map_location="cpu", weights_only=False)
        if int(blob["total_steps"]) != total_steps:
            raise ValueError(
                f"resume total_steps={blob['total_steps']} != current {total_steps}; "
                "pass the same --epochs/--max-steps/--batch-size as the original run"
            )
        step = int(blob["step"])
        best_recall = float(blob["best_recall"])
        best_rare_recall = float(blob["best_rare_recall"])
        best_val_score = float(blob["best_val_score"])
        opt.load_state_dict(blob["optimizer"])
        scaler.load_state_dict(blob["scaler"])
        _load_queue(queue, blob.get("queue"))
        _load_queue(sparse_queue, blob.get("sparse_queue"))
        pending_micro = [
            tuple(t.to(device) for t in micro) for micro in blob.get("pending_micro") or []
        ]
        skip = step * micro_per_step + len(pending_micro)
        log.info("resume from step=%s skip_micro=%s", step, skip)
        for i in range(skip):
            next_micro()
            log_progress(log, i + 1, skip, 10000, "resume skip micro-batches")
        _restore_rng(blob["rng"])
        if step >= total_steps:
            log.info("resume step=%s already reached total_steps=%s", step, total_steps)
            return best_path if best_path.exists() else last_path

    try:
        while step < total_steps:
            if step >= total_steps:
                break
            batch = next_micro()
            if freeze_layers > 0 and freeze_until_step is not None:
                apply_freeze_schedule(model, freeze_layers, step, freeze_until_step)
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            dev_batch = tuple(
                t.to(device, non_blocking=device == "cuda") for t in batch
            )
            if gradcache:
                pending_micro.append(dev_batch)
                per_step = global_bsz // micro_bsz
                if len(pending_micro) < per_step:
                    continue
                micro_list = pending_micro[:per_step]
                pending_micro = pending_micro[per_step:]
                pos_keys = torch.cat([m[4] for m in micro_list], dim=0)
                queued = queue.get()
                queued_keys = queue.get_keys()
                opt.zero_grad(set_to_none=True)
                loss, d = gradcache_nce_step(
                    model,
                    micro_list,
                    temperature,
                    pos_keys,
                    nce,
                    cfg,
                    queue=queued,
                    queue_keys=queued_keys,
                    scaler=scaler,
                )
            else:
                q_ids, q_mask, d_ids, d_mask, pos_keys = dev_batch
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device == "cuda"):
                    queued = queue.get()
                    queued_keys = queue.get_keys()
                    if cfg.sparse:
                        q, q_sparse = model.encode_sparse(q_ids, q_mask, role="query")
                        d, d_sparse = model.encode_sparse(d_ids, d_mask, role="doc")
                        queued_sparse = None if sparse_queue is None else sparse_queue.get()
                        queued_sparse_keys = (
                            None if sparse_queue is None else sparse_queue.get_keys()
                        )
                        loss = nce(
                            q, d, temperature, queued, pos_keys, queued_keys
                        ) + info_nce(
                            q_sparse,
                            d_sparse,
                            temperature,
                            queued_sparse,
                            pos_keys,
                            queued_sparse_keys,
                        )
                    else:
                        q = model(q_ids, q_mask, role="query")
                        d = model(d_ids, d_mask, role="doc")
                        loss = nce(q, d, temperature, queued, pos_keys, queued_keys)
                    scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if log.isEnabledFor(logging.DEBUG):
                log.debug(
                    "step=%s masked_false_negatives=%s",
                    step,
                    count_masked_false_negatives(pos_keys, queued_keys),
                )
            # Enqueue after the loss so this step's docs are not also queue negatives.
            if not cfg.sparse and queue_size > 0:
                queue.enqueue(d, pos_keys)
            if sparse_queue is not None and not gradcache:
                sparse_queue.enqueue(d_sparse, pos_keys)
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
            if step % 50 == 0:
                persist_resume()
            if step % eval_every == 0 or step == total_steps:
                log.info("validation start step=%s", step)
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
                wiki_score = val_checkpoint_score(recall, rare)
                beir_ndcg = None
                if val_beir_blend > 0:
                    beir_ndcg = beir_val_ndcg_mean(
                        model,
                        tokenizer,
                        data_dir,
                        device,
                        max_queries=val_beir_max_queries,
                    )
                val_score = blended_val_score(wiki_score, beir_ndcg, val_beir_blend)
                log.info(
                    "val_recall@10=%.4f rare_recall@10=%.4f wiki_score=%.4f beir_ndcg=%s "
                    "val_score=%.4f step=%s",
                    recall,
                    rare,
                    wiki_score,
                    f"{beir_ndcg:.4f}" if beir_ndcg is not None else "—",
                    val_score,
                    step,
                )
                _append_metrics(
                    metrics_path,
                    {
                        "step": step,
                        "val_recall@10": recall,
                        "rare_recall@10": rare,
                        "wiki_checkpoint_score": wiki_score,
                        "beir_ndcg@10": beir_ndcg,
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
                    if save_step_checkpoints:
                        step_dir = out_dir / f"step-{step}"
                        save_checkpoint(
                            step_dir,
                            model,
                            tokenizer,
                            extra={
                                "stage": stage,
                                "val_checkpoint_score": val_score,
                                "step": step,
                                "seed": seed,
                            },
                        )
                        recent_step_ckpts.append(step_dir)
                        if len(recent_step_ckpts) > 3:
                            recent_step_ckpts.pop(0)
                model.train()
                persist_resume()
    except KeyboardInterrupt:
        persist_resume()
        log.warning("interrupted; resume with --resume --out %s", out_dir)
        raise

    persist_resume()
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
            log.info(
                "val cache tokenize title=%s rare=%s chunks=%s",
                len(queries),
                len(rare),
                len(chunks),
            )
            chunk_ids = []
            for i, chunk in enumerate(chunks, start=1):
                chunk_ids.append(tokenizer.encode(chunk["text"], max_len=max_len))
                log_progress(log, i, len(chunks), 10000, "val cache chunks")
            cache = {
                "kind": "corpus",
                "query_ids": [tokenizer.encode(r["query"], max_len=max_len) for r in queries],
                "chunk_ids": chunk_ids,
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


def _encode_id_batches(model, seqs, max_len, device, batch_size: int = 32, role: str = "doc"):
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
