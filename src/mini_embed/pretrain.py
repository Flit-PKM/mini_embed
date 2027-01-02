"""JEPA-style self-supervised pretrain for SphereEncoder (Phase 2)."""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mini_embed.checkpoint import load_model, save_checkpoint
from mini_embed.config import ModelConfig
from mini_embed.data import file_sha256, read_jsonl
from mini_embed.log import ensure_logging, get_logger
from mini_embed.model import SphereEncoder, build_model, count_params, l2norm
from mini_embed.tokenizer import ByteBPE, pad_batch
from mini_embed.train import (
    _append_metrics,
    _data_max_len,
    _load_val_cache,
    beir_val_ndcg_mean,
    blended_val_score,
    git_commit,
    seed_everything,
    val_checkpoint_score,
    validation_recall,
)

log = get_logger("pretrain")

# Chosen for 8GB VRAM + conv-w-sw (6×384 @128): dual forward; see JEPA.md § implemented defaults.
DEFAULT_BATCH_SIZE = 32
DEFAULT_MASK_RATIO = 0.25
DEFAULT_VICREG_VAR = 25.0
DEFAULT_VICREG_COV = 1.0
DEFAULT_EMA_START = 0.996


class JEPAPredictor(nn.Module):
    def __init__(self, dim: int, hidden_mult: int = 4):
        super().__init__()
        hidden = dim * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(dim + 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        context: torch.Tensor,
        span_start: torch.Tensor,
        span_end: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:
        denom = max(max_len, 1)
        start_f = span_start.to(dtype=context.dtype) / denom
        end_f = span_end.to(dtype=context.dtype) / denom
        pos = torch.stack([start_f, end_f], dim=-1)
        return self.net(torch.cat([context, pos], dim=-1))


def apply_span_mask_embeds(
    embeds: torch.Tensor,
    pad_mask: torch.Tensor,
    span_start: torch.Tensor,
    span_end: torch.Tensor,
    mask_vec: torch.Tensor,
) -> torch.Tensor:
    """Replace token embeddings on [start:end); skip pad positions."""
    out = embeds.clone()
    bsz, seq, _ = embeds.shape
    for b in range(bsz):
        s = int(span_start[b].item())
        e = int(span_end[b].item())
        e = min(e, seq)
        if s >= e:
            continue
        valid = pad_mask[b, s:e].bool()
        if valid.any():
            idx = torch.arange(s, e, device=embeds.device)[valid]
            out[b, idx] = mask_vec
    return out


def pool_span_mean(
    h: torch.Tensor, pad_mask: torch.Tensor, span_start: torch.Tensor, span_end: torch.Tensor
) -> torch.Tensor:
    bsz = h.size(0)
    pooled = []
    for b in range(bsz):
        s = int(span_start[b].item())
        e = int(span_end[b].item())
        valid_len = int(pad_mask[b].sum().item())
        e = min(e, valid_len, h.size(1))
        if e <= s:
            pooled.append(h[b, max(s, 0)])
        else:
            pooled.append(h[b, s:e].mean(dim=0))
    return l2norm(torch.stack(pooled, dim=0))


def jepa_cosine_loss(z_pred: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
    z_pred = l2norm(z_pred)
    z_tgt = l2norm(z_tgt.detach())
    return (1.0 - (z_pred * z_tgt).sum(dim=-1)).mean()


def vicreg_loss(
    z: torch.Tensor,
    lambda_var: float = DEFAULT_VICREG_VAR,
    lambda_cov: float = DEFAULT_VICREG_COV,
    std_target: float = 1.0,
) -> torch.Tensor:
    z = z - z.mean(dim=0)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(std_target - std).mean()
    n = z.size(0)
    cov = (z.T @ z) / max(n - 1, 1)
    cov_loss = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / z.size(1)
    return lambda_var * var_loss + lambda_cov * cov_loss


class CollapseProjector(nn.Module):
    def __init__(self, dim: int, proj_dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, proj_dim, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.proj(z)


def logdet_collapse_loss(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    z = z - z.mean(dim=0)
    n = z.size(0)
    cov = (z.T @ z) / max(n - 1, 1)
    d = z.size(1)
    eye = torch.eye(d, device=z.device, dtype=z.dtype)
    return -torch.linalg.slogdet(cov + eps * eye).logabsdet


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    """Lightweight SIGReg-style Gaussianity pressure on batch embeddings."""
    z = z - z.mean(dim=0)
    std = z.std(dim=0) + 1e-4
    z_n = z / std
    n = z.size(0)
    cov = (z_n.T @ z_n) / max(n - 1, 1)
    off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    var_pen = (std - 1.0).pow(2).mean()
    return off_diag + var_pen


def barlow_twins_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    z1 = (z1 - z1.mean(0)) / (z1.std(0) + 1e-4)
    z2 = (z2 - z2.mean(0)) / (z2.std(0) + 1e-4)
    n = z1.size(0)
    c = z1.T @ z2 / n
    on_diag = (c.diagonal() - 1).pow(2).sum()
    off_diag = (c.pow(2).sum() - c.diagonal().pow(2).sum())
    return on_diag + off_diag


def collapse_stats(z: torch.Tensor) -> dict[str, float]:
    z = z.detach().float()
    if z.size(0) < 2:
        return {"mean_cosine": 0.0, "eff_rank": float(z.size(1)), "dim_std_mean": 0.0}
    z_n = l2norm(z)
    cos = z_n @ z_n.T
    triu = torch.triu_indices(cos.size(0), cos.size(1), offset=1)
    mean_cos = float(cos[triu[0], triu[1]].mean().item()) if triu.numel() > 0 else 0.0
    z0 = z - z.mean(dim=0)
    cov = (z0.T @ z0) / max(z.size(0) - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(1e-8)
    eff_rank = float((eig.sum() ** 2 / (eig.pow(2).sum() + 1e-8)).item())
    return {
        "mean_cosine": mean_cos,
        "eff_rank": eff_rank,
        "dim_std_mean": float(z.std(dim=0).mean().item()),
    }


@torch.no_grad()
def ema_update(target: SphereEncoder, source: SphereEncoder, momentum: float) -> None:
    for pt, ps in zip(target.parameters(), source.parameters(), strict=True):
        pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)


def ema_momentum(step: int, total_steps: int, start: float = DEFAULT_EMA_START) -> float:
    if total_steps <= 1:
        return 1.0
    progress = step / max(total_steps - 1, 1)
    return 1.0 - (1.0 - start) * 0.5 * (1.0 + math.cos(math.pi * progress))


class ChunkTextDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer: ByteBPE, max_len: int):
        self.ids = [tokenizer.encode(row["text"], max_len=max_len) for row in rows]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> list[int]:
        return self.ids[idx]


def sample_spans(
    lengths: list[int], mask_ratio: float, rng: random.Random
) -> tuple[list[int], list[int]]:
    starts, ends = [], []
    for length in lengths:
        length = max(length, 1)
        span = max(1, min(length, int(round(length * mask_ratio))))
        if span >= length:
            span = max(1, length - 1)
        start = rng.randint(0, length - span)
        starts.append(start)
        ends.append(start + span)
    return starts, ends


def sample_sentence_spans(
    batch_ids: list[list[int]],
    mask_ratio: float,
    rng: random.Random,
    tokenizer: ByteBPE,
) -> tuple[list[int], list[int]]:
    """Mask spans aligned to decoded sentence boundaries where possible."""
    starts, ends = [], []
    for ids in batch_ids:
        length = len(ids)
        length = max(length, 1)
        text = tokenizer.decode(ids)
        boundaries = [0]
        for i, ch in enumerate(text):
            if ch in ".!?\n" and i + 1 < len(text):
                boundaries.append(i + 1)
        if boundaries[-1] != len(text):
            boundaries.append(len(text))
        if len(boundaries) <= 1:
            s, e = sample_spans([length], mask_ratio, rng)
            starts.extend(s)
            ends.extend(e)
            continue
        n_sent = max(1, len(boundaries) - 1)
        target = max(1, int(round(n_sent * mask_ratio)))
        pick = rng.randint(0, max(n_sent - target, 0))
        char_s = boundaries[pick]
        char_e = boundaries[min(pick + target, n_sent)]
        # Map rough char span to token indices by re-encoding prefix
        pre = tokenizer.encode(text[:char_s])
        mid = tokenizer.encode(text[:char_e])
        s_tok = min(len(pre), length - 1)
        e_tok = max(s_tok + 1, min(len(mid), length))
        starts.append(s_tok)
        ends.append(e_tok)
    return starts, ends


def collate_jepa(
    batch: list[list[int]],
    max_len: int,
    mask_ratio: float,
    rng: random.Random,
    mask_style: str = "span",
    tokenizer: ByteBPE | None = None,
) -> tuple[torch.Tensor, ...]:
    ids, mask = pad_batch(batch, max_len=max_len)
    pad_mask = torch.tensor(mask, dtype=torch.long)
    lengths = [sum(row) for row in mask]
    if mask_style == "sentence" and tokenizer is not None:
        starts, ends = sample_sentence_spans(batch, mask_ratio, rng, tokenizer)
    else:
        starts, ends = sample_spans(lengths, mask_ratio, rng)
    return (
        torch.tensor(ids, dtype=torch.long),
        pad_mask,
        torch.tensor(starts, dtype=torch.long),
        torch.tensor(ends, dtype=torch.long),
    )


class JEPAModule(nn.Module):
    def __init__(self, encoder: SphereEncoder):
        super().__init__()
        self.encoder = encoder
        self.target_encoder = copy.deepcopy(encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.target_encoder.eval()
        dim = encoder.cfg.dim
        self.mask_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.predictor = JEPAPredictor(dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        pad_mask: torch.Tensor,
        span_start: torch.Tensor,
        span_end: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            h_tgt, _, _ = self.target_encoder.token_states(input_ids, pad_mask)
            z_tgt = pool_span_mean(h_tgt, pad_mask, span_start, span_end)

        embeds = self.encoder.tok(input_ids)
        masked = apply_span_mask_embeds(embeds, pad_mask, span_start, span_end, self.mask_token)
        h_ctx, _, _ = self.encoder.token_states(input_ids, pad_mask, token_embeds=masked)
        z_ctx = self.encoder.pool(h_ctx, pad_mask)
        z_pred = self.predictor(z_ctx, span_start, span_end, input_ids.size(1))
        return z_pred, z_tgt, z_ctx

    def context_encoder(self) -> SphereEncoder:
        return self.encoder


def _save_ema_aux(out_dir: Path, module: JEPAModule) -> None:
    torch.save(
        {
            "target_encoder": module.target_encoder.state_dict(),
            "predictor": module.predictor.state_dict(),
            "mask_token": module.mask_token.detach().cpu(),
        },
        out_dir / "jepa_aux.pt",
    )


def _load_ema_aux(path: Path, module: JEPAModule, device: str) -> None:
    base = path if path.is_dir() else path.parent
    aux_path = base / "jepa_aux.pt"
    if not aux_path.is_file():
        return
    payload = torch.load(aux_path, map_location=device, weights_only=True)
    module.target_encoder.load_state_dict(payload["target_encoder"])
    module.predictor.load_state_dict(payload["predictor"])
    module.mask_token.data.copy_(payload["mask_token"].to(device))


def pretrain(
    data_dir: Path,
    out_dir: Path,
    init: Path | None = None,
    cfg: ModelConfig | None = None,
    sphere: bool = True,
    epochs: int = 1,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = 3e-4,
    max_steps: int | None = None,
    seed: int = 42,
    eval_every: int = 500,
    device: str | None = None,
    optimizer: str = "adamw",
    weight_decay: float = 0.01,
    mask_ratio: float = DEFAULT_MASK_RATIO,
    vicreg_weight: float = 1.0,
    vicreg_var: float = DEFAULT_VICREG_VAR,
    vicreg_cov: float = DEFAULT_VICREG_COV,
    val_queries: int = 512,
    chunks_path: Path | None = None,
    grad_accum_steps: int = 1,
    anti_collapse: str = "vicreg",
    collapse_proj_dim: int | None = 64,
    mask_style: str = "span",
    val_beir_blend: float = 0.0,
    val_beir_max_queries: int = 32,
) -> Path:
    ensure_logging()
    generator = seed_everything(seed)
    rng = random.Random(seed + 991)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    chunks_path = chunks_path or (data_dir / "train_chunks.jsonl")
    if not chunks_path.is_file():
        raise FileNotFoundError(
            f"missing {chunks_path}; run prepare or "
            f"python -m mini_embed backfill-train-chunks --data {data_dir}"
        )

    tokenizer = ByteBPE.load(data_dir / "tokenizer.json")
    chunk_rows = read_jsonl(chunks_path)
    if not chunk_rows:
        raise RuntimeError(f"no rows in {chunks_path}")

    val_path = data_dir / "pairs_val.jsonl"
    val_rows = read_jsonl(val_path) if val_path.is_file() else []

    data_max_len = _data_max_len(data_dir)
    if init is not None:
        log.info("pretrain init from %s", init)
        model, tokenizer, _ = load_model(init, device="cpu", packed=False)
        cfg = model.cfg
    else:
        cfg = cfg or ModelConfig(sphere=sphere, ternary=False)
        cfg.sphere = sphere
        cfg.vocab_size = tokenizer.vocab_size
        cfg.max_len = data_max_len
        model = build_model(cfg)

    if not isinstance(model, SphereEncoder):
        raise ValueError("JEPA pretrain requires a shared SphereEncoder (not DualEncoder)")

    module = JEPAModule(model)
    if init is not None:
        _load_ema_aux(init, module, device)
    module.to(device)
    collapse_proj: CollapseProjector | None = None
    if anti_collapse in ("logdet", "sigreg") and collapse_proj_dim:
        collapse_proj = CollapseProjector(model.cfg.dim, collapse_proj_dim).to(device)

    params = (
        list(module.encoder.parameters())
        + list(module.predictor.parameters())
        + [module.mask_token]
    )
    if collapse_proj is not None:
        params.extend(list(collapse_proj.parameters()))
    if optimizer == "adamw":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    elif optimizer == "adam":
        opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("optimizer must be 'adam' or 'adamw'")

    dataset = ChunkTextDataset(chunk_rows, tokenizer, cfg.max_len)

    def _collate(batch):
        return collate_jepa(
            batch,
            cfg.max_len,
            mask_ratio,
            rng,
            mask_style=mask_style,
            tokenizer=tokenizer,
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        drop_last=len(dataset) >= batch_size,
        generator=generator,
        pin_memory=device == "cuda",
    )

    val_cache = _load_val_cache(
        data_dir, tokenizer, val_rows, cfg.max_len, max_queries=val_queries, seed=seed
    )
    steps_per_epoch = max(len(loader), 1)
    total_steps = max_steps or (epochs * steps_per_epoch)
    warmup = min(100, max(total_steps // 10, 1))
    eval_every = max(eval_every, 1)

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "git_commit": git_commit(),
        "stage": "jepa-pretrain",
        "init": str(init) if init else None,
        "data_dir": str(data_dir),
        "train_chunks": len(chunk_rows),
        "batch_size": batch_size,
        "lr": lr,
        "max_steps": total_steps,
        "seed": seed,
        "mask_ratio": mask_ratio,
        "vicreg_weight": vicreg_weight,
        "vicreg_var": vicreg_var,
        "vicreg_cov": vicreg_cov,
        "distance": "cosine",
        "anti_collapse": anti_collapse,
        "collapse_proj_dim": collapse_proj_dim,
        "grad_accum_steps": grad_accum_steps,
        "mask_style": mask_style,
        "chunks_path": str(chunks_path),
        "val_beir_blend": val_beir_blend,
        "ema_start": DEFAULT_EMA_START,
        "device": device,
        "config": module.encoder.cfg.to_dict(),
        "optimizer": optimizer,
        "weight_decay": weight_decay,
        "data_manifest_sha256": file_sha256(data_dir / "manifest.json")
        if (data_dir / "manifest.json").exists()
        else None,
        "train_chunks_sha256": file_sha256(chunks_path),
    }
    manifest["params"] = count_params(module.encoder)
    (out_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    metrics_path = out_dir / "metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best_val_score = -1.0
    best_recall = 0.0
    best_rare = 0.0
    best_path = out_dir / "best"
    step = 0
    module.train()
    module.target_encoder.eval()

    log.info(
        "pretrain start chunks=%s batch=%s steps=%s lr=%.2e mask=%.2f device=%s",
        len(chunk_rows),
        batch_size,
        total_steps,
        lr,
        mask_ratio,
        device,
    )

    accum = max(int(grad_accum_steps), 1)
    accum_loss: torch.Tensor | None = None
    accum_n = 0
    while step < total_steps:
        for batch in loader:
            if step >= total_steps:
                break
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            batch_dev = [t.to(device, non_blocking=True) for t in batch]
            input_ids, pad_mask, span_start, span_end = batch_dev
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                z_pred, z_tgt, z_ctx = module(input_ids, pad_mask, span_start, span_end)
                loss_j = jepa_cosine_loss(z_pred, z_tgt)
                z_ac = z_pred
                if collapse_proj is not None:
                    z_ac = collapse_proj(z_pred)
                if anti_collapse == "vicreg":
                    loss_c = vicreg_loss(
                        z_ac, lambda_var=vicreg_var, lambda_cov=vicreg_cov
                    )
                elif anti_collapse == "logdet":
                    loss_c = logdet_collapse_loss(z_ac)
                elif anti_collapse == "sigreg":
                    loss_c = sigreg_loss(z_ac)
                elif anti_collapse == "barlow":
                    loss_c = barlow_twins_loss(z_ac, z_ctx)
                else:
                    raise ValueError(f"unknown anti_collapse={anti_collapse!r}")
                loss = loss_j + vicreg_weight * loss_c
            if accum_loss is None:
                accum_loss = loss / accum
            else:
                accum_loss = accum_loss + loss / accum
            accum_n += 1
            if accum_n < accum:
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(accum_loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            accum_loss = None
            accum_n = 0
            m = ema_momentum(step, total_steps)
            ema_update(module.target_encoder, module.encoder, m)

            if step % 50 == 0:
                stats = collapse_stats(z_pred)
                row = {
                    "step": step,
                    "loss": float(loss.item()),
                    "loss_jepa": float(loss_j.item()),
                    "loss_collapse": float(loss_c.item()),
                    "lr": lr_at(step),
                    "ema_m": m,
                    **stats,
                }
                if device == "cuda":
                    row["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
                log.info(
                    "step=%s loss=%.4f jepa=%.4f collapse=%.4f mean_cos=%.3f eff_rank=%.1f",
                    step,
                    row["loss"],
                    row["loss_jepa"],
                    row["loss_collapse"],
                    stats["mean_cosine"],
                    stats["eff_rank"],
                )
                _append_metrics(metrics_path, row)
            step += 1

            if step % eval_every == 0 or step == total_steps:
                enc = module.context_encoder()
                recall, rare = validation_recall(
                    enc,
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
                        enc,
                        tokenizer,
                        data_dir,
                        device,
                        max_queries=val_beir_max_queries,
                    )
                val_score = blended_val_score(wiki_score, beir_ndcg, val_beir_blend)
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
                    best_val_score = val_score
                    best_recall = recall
                    best_rare = rare
                    save_checkpoint(
                        best_path,
                        enc,
                        tokenizer,
                        extra={
                            "stage": "jepa-pretrain",
                            "val_recall@10": recall,
                            "rare_recall@10": rare,
                            "val_checkpoint_score": val_score,
                            "step": step,
                            "seed": seed,
                        },
                    )
                    _save_ema_aux(best_path, module)
                    log.info("saved best pretrain ckpt val_score=%.4f", val_score)
                module.train()
                module.target_encoder.eval()

    enc = module.context_encoder()
    if not best_path.exists():
        save_checkpoint(
            best_path,
            enc,
            tokenizer,
            extra={"stage": "jepa-pretrain", "step": step, "seed": seed},
        )
        _save_ema_aux(best_path, module)
    last_path = out_dir / "last"
    save_checkpoint(
        last_path,
        enc,
        tokenizer,
        extra={
            "stage": "jepa-pretrain",
            "val_recall@10": best_recall,
            "rare_recall@10": best_rare,
            "val_checkpoint_score": best_val_score,
            "step": step,
            "seed": seed,
        },
    )
    _save_ema_aux(last_path, module)
    manifest["best_val_checkpoint_score"] = best_val_score
    manifest["steps"] = step
    (out_dir / "run.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("pretrain done steps=%s best_val=%.4f", step, best_val_score)
    return best_path


def smoke_pretrain(
    data_dir: Path,
    cfg: ModelConfig | None = None,
    *,
    out_dir: Path | None = None,
    sphere: bool = True,
    device: str | None = None,
    steps: int = 2,
    seed: int = 0,
) -> Path:
    ensure_logging()
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    chunks_path = data_dir / "train_chunks.jsonl"
    if not chunks_path.is_file():
        raise FileNotFoundError(f"smoke pretrain needs {chunks_path}")
    out = out_dir or (data_dir.parent / ".smoke_jepa")
    return pretrain(
        data_dir=data_dir,
        out_dir=out,
        cfg=cfg,
        sphere=sphere,
        epochs=1,
        batch_size=4,
        max_steps=steps,
        eval_every=max(steps, 1),
        device=device,
        seed=seed,
    )