"""Combined JEPA + contrastive training (interleave schedule c)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mini_embed.checkpoint import load_model, save_checkpoint
from mini_embed.config import ModelConfig
from mini_embed.data import read_jsonl
from mini_embed.log import ensure_logging, get_logger
from mini_embed.model import build_model
from mini_embed.pretrain import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MASK_RATIO,
    ChunkTextDataset,
    JEPAModule,
    collate_jepa,
    jepa_cosine_loss,
    vicreg_loss,
)
from mini_embed.tokenizer import ByteBPE
from mini_embed.train import (
    PairDataset,
    _load_val_cache,
    beir_val_ndcg_mean,
    blended_val_score,
    collate,
    filter_pairs_by_source,
    git_commit,
    info_nce,
    seed_everything,
    val_checkpoint_score,
    validation_recall,
)

log = get_logger("jepa_mix")


def contrastive_weight(step: int, warmup_steps: int, max_weight: float) -> float:
    if warmup_steps <= 0:
        return max_weight
    if step >= warmup_steps:
        return max_weight
    return max_weight * (step / max(warmup_steps, 1))


def train_jepa_mix(
    data_dir: Path,
    out_dir: Path,
    *,
    init: Path | None = None,
    cfg: ModelConfig | None = None,
    sphere: bool = True,
    epochs: int = 1,
    jepa_batch_size: int = DEFAULT_BATCH_SIZE,
    pair_batch_size: int = 64,
    lr: float = 3e-4,
    max_steps: int | None = None,
    seed: int = 42,
    eval_every: int = 500,
    device: str | None = None,
    temperature: float = 0.05,
    mask_ratio: float = DEFAULT_MASK_RATIO,
    vicreg_weight: float = 1.0,
    contrastive_weight_max: float = 1.0,
    contrastive_warmup_steps: int = 4000,
    chunks_path: Path | None = None,
    train_sources: str | None = None,
    val_queries: int = 512,
    val_beir_blend: float = 0.0,
    val_beir_max_queries: int = 32,
) -> Path:
    from mini_embed.train import _data_max_len

    ensure_logging()
    generator = seed_everything(seed)
    rng = random.Random(seed + 17)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    chunks_file = chunks_path or (data_dir / "train_chunks.jsonl")
    if not chunks_file.is_file():
        raise FileNotFoundError(chunks_file)

    tokenizer = ByteBPE.load(data_dir / "tokenizer.json")
    chunk_rows = read_jsonl(chunks_file)
    train_rows = filter_pairs_by_source(read_jsonl(data_dir / "pairs_train.jsonl"), train_sources)
    val_rows = read_jsonl(data_dir / "pairs_val.jsonl")
    if not chunk_rows or not train_rows:
        raise RuntimeError("need train chunks and pairs")

    data_max_len = _data_max_len(data_dir)
    if init is not None:
        model, tokenizer, _ = load_model(init, device="cpu", packed=False)
        cfg = model.cfg
    else:
        cfg = cfg or ModelConfig(sphere=sphere, ternary=False)
        cfg.sphere = sphere
        cfg.vocab_size = tokenizer.vocab_size
        cfg.max_len = data_max_len
        model = build_model(cfg)

    module = JEPAModule(model)
    module.to(device)
    opt = torch.optim.AdamW(
        list(module.encoder.parameters())
        + list(module.predictor.parameters())
        + [module.mask_token],
        lr=lr,
        weight_decay=0.01,
    )

    chunk_loader = DataLoader(
        ChunkTextDataset(chunk_rows, tokenizer, cfg.max_len),
        batch_size=jepa_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_jepa(b, cfg.max_len, mask_ratio, rng),
        drop_last=True,
        generator=generator,
    )
    pair_loader = DataLoader(
        PairDataset(train_rows, tokenizer, cfg.max_len),
        batch_size=pair_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate(b, cfg.max_len),
        drop_last=True,
        generator=generator,
    )
    chunk_it = iter(chunk_loader)
    pair_it = iter(pair_loader)

    steps_per_epoch = min(len(chunk_loader), len(pair_loader))
    total_steps = max_steps or (epochs * max(steps_per_epoch, 1))
    val_cache = _load_val_cache(
        data_dir, tokenizer, val_rows, cfg.max_len, max_queries=val_queries, seed=seed
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(
        json.dumps(
            {
                "stage": "jepa-mix",
                "git_commit": git_commit(),
                "max_steps": total_steps,
                "contrastive_warmup_steps": contrastive_warmup_steps,
                "contrastive_weight_max": contrastive_weight_max,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_score = -1.0
    best_path = out_dir / "best"
    step = 0
    module.train()
    module.target_encoder.eval()

    while step < total_steps:
        try:
            jepa_batch = next(chunk_it)
        except StopIteration:
            chunk_it = iter(chunk_loader)
            jepa_batch = next(chunk_it)
        try:
            pair_batch = next(pair_it)
        except StopIteration:
            pair_it = iter(pair_loader)
            pair_batch = next(pair_it)

        w_ct = contrastive_weight(step, contrastive_warmup_steps, contrastive_weight_max)
        opt.zero_grad(set_to_none=True)
        input_ids, pad_mask, span_start, span_end = [t.to(device) for t in jepa_batch]
        z_pred, z_tgt, _ = module(input_ids, pad_mask, span_start, span_end)
        loss_j = jepa_cosine_loss(z_pred, z_tgt)
        loss_v = vicreg_loss(z_pred)
        q_ids, q_mask, d_ids, d_mask, pos_keys = [t.to(device) for t in pair_batch]
        q = module.encoder(q_ids, q_mask, role="query")
        d = module.encoder(d_ids, d_mask, role="doc")
        loss_c = info_nce(q, d, temperature, None, pos_keys)
        loss = loss_j + vicreg_weight * loss_v + w_ct * loss_c
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        m = 0.996
        with torch.no_grad():
            for pt, ps in zip(
                module.target_encoder.parameters(),
                module.encoder.parameters(),
                strict=True,
            ):
                pt.data.mul_(m).add_(ps.data, alpha=1.0 - m)

        step += 1
        if step % 50 == 0:
            log.info(
                "step=%s loss=%.4f jepa=%.4f nce=%.4f w=%.3f",
                step,
                float(loss.item()),
                float(loss_j.item()),
                float(loss_c.item()),
                w_ct,
            )

        if step % eval_every == 0 or step == total_steps:
            enc = module.encoder
            enc.eval()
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
                    enc, tokenizer, data_dir, device, max_queries=val_beir_max_queries
                )
            val_score = blended_val_score(wiki_score, beir_ndcg, val_beir_blend)
            if val_score >= best_score:
                best_score = val_score
                save_checkpoint(
                    best_path,
                    enc,
                    tokenizer,
                    extra={"stage": "jepa-mix", "val_checkpoint_score": val_score, "step": step},
                )
            enc.train()
            module.train()

    last = out_dir / "last"
    save_checkpoint(
        last,
        module.encoder,
        tokenizer,
        extra={"stage": "jepa-mix", "step": step, "seed": seed},
    )
    log.info("jepa-mix done steps=%s best=%.4f", step, best_score)
    return best_path if best_path.exists() else last