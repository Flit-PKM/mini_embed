from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from mini_embed.config import ModelConfig
from mini_embed.log import get_logger
from mini_embed.model import (
    DualEncoder,
    SphereEncoder,
    TernaryLinear,
    build_model,
    checkpoint_state_dict,
    ternarize,
)
from mini_embed.tokenizer import ByteBPE

log = get_logger("checkpoint")


def save_checkpoint(
    path: Path,
    model: SphereEncoder | DualEncoder,
    tokenizer: ByteBPE,
    extra: dict | None = None,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    tokenizer.save(path / "tokenizer.json")
    torch.save(checkpoint_state_dict(model), path / "weights.pt")
    cfg = model.cfg.to_dict()
    model_id = _model_id(cfg, tokenizer, path / "weights.pt")
    meta = {
        "model_id": model_id,
        "config": cfg,
        "tokenizer_hash": tokenizer.fingerprint(),
        **(extra or {}),
    }
    (path / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if model.cfg.ternary:
        _export_ternary(path, model)
    log.info("saved checkpoint path=%s model_id=%s ternary=%s", path, model_id, model.cfg.ternary)


def load_model(
    path: Path, device: str = "cpu", packed: bool | None = None
) -> tuple[SphereEncoder | DualEncoder, ByteBPE, dict]:
    meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig.from_dict(meta["config"])
    tokenizer = ByteBPE.load(path / "tokenizer.json")
    model = build_model(cfg)
    state = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=False)
    did_pack = False
    if cfg.ternary:
        ternary_path = path / "ternary.pt"
        embed_path = path / "embeddings_int8.pt"
        use_packed = True if packed is None else packed
        if use_packed and ternary_path.exists():
            _pack_ternary_weights(model, ternary_path)
            if embed_path.exists():
                _load_int8_embeddings(model, embed_path)
            did_pack = True
        elif not use_packed:
            # QAT init keeps float latent weights.
            pass
        else:
            _freeze_ternary_weights(model)
    model.to(device)
    model.eval()
    log.debug(
        "loaded checkpoint path=%s device=%s model_id=%s packed=%s",
        path,
        device,
        meta.get("model_id"),
        did_pack,
    )
    return model, tokenizer, meta


def average_checkpoints(paths: list[Path], out: Path, extra: dict | None = None) -> Path:
    """Element-wise mean of float weights; copies tokenizer/config from first path."""
    if not paths:
        raise ValueError("average_checkpoints needs at least one checkpoint")
    paths = [Path(p) for p in paths]
    for p in paths:
        if not (p / "weights.pt").is_file():
            raise FileNotFoundError(p / "weights.pt")
    first_model, tokenizer, meta = load_model(paths[0], device="cpu", packed=False)
    states = [torch.load(p / "weights.pt", map_location="cpu", weights_only=True) for p in paths]
    keys = states[0].keys()
    avg = {
        k: sum(s[k].float() for s in states) / len(states)
        for k in keys
        if torch.is_floating_point(states[0][k])
    }
    for k in keys:
        if k not in avg:
            avg[k] = states[0][k]
    first_model.load_state_dict(avg, strict=False)
    blend_meta = {
        **(extra or {}),
        "averaged_from": [str(p) for p in paths],
        "stage": (extra or {}).get("stage", meta.get("stage", "soup")),
    }
    save_checkpoint(out, first_model, tokenizer, extra=blend_meta)
    log.info("averaged %s checkpoints -> %s", len(paths), out)
    return out


def _model_id(cfg: dict, tokenizer: ByteBPE, weights_path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(
        json.dumps({"config": cfg, "tok": tokenizer.fingerprint()}, sort_keys=True).encode()
    )
    digest.update(weights_path.read_bytes())
    return digest.hexdigest()[:12]


def _embedding_tables(model: nn.Module) -> list[tuple[str, nn.Embedding]]:
    if isinstance(model, DualEncoder):
        return [("query", model.query_encoder.tok), ("doc", model.doc_encoder.tok)]
    return [("tok", model.tok)]


def _export_ternary(path: Path, model: nn.Module) -> None:
    payload = {}
    for name, module in model.named_modules():
        if isinstance(module, TernaryLinear) and module.weight.numel() > 0:
            codes, scale = ternarize(module.weight.detach())
            payload[name] = {"codes": codes.to(torch.int8).cpu(), "scale": float(scale.cpu())}
    torch.save(payload, path / "ternary.pt")
    tables = {}
    for name, emb in _embedding_tables(model):
        weight = emb.weight.detach().cpu()
        scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-5) / 127.0
        q = (weight / scale).round().clamp(-127, 127).to(torch.int8)
        tables[name] = {"codes": q, "scale": scale.squeeze(1)}
    torch.save(tables if len(tables) > 1 else tables["tok"], path / "embeddings_int8.pt")


def _freeze_ternary_weights(model: nn.Module) -> None:
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, TernaryLinear) and module.weight.numel() > 0:
                module.weight.copy_(module.quantized_weight())


def _pack_ternary_weights(model: nn.Module, ternary_path: Path) -> None:
    payload = torch.load(ternary_path, map_location="cpu", weights_only=True)
    modules = dict(model.named_modules())
    for name, item in payload.items():
        module = modules.get(name)
        if not isinstance(module, TernaryLinear):
            raise RuntimeError(f"ternary export missing module {name}")
        module.pack(item["codes"], float(item["scale"]))


def _dequant_table(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return codes.to(dtype=torch.float32) * scale.to(dtype=torch.float32).unsqueeze(1)


def _load_int8_embeddings(model: nn.Module, embed_path: Path) -> None:
    payload = torch.load(embed_path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        if isinstance(model, DualEncoder) and "query" in payload:
            model.query_encoder.tok.weight.copy_(
                _dequant_table(payload["query"]["codes"], payload["query"]["scale"])
            )
            model.doc_encoder.tok.weight.copy_(
                _dequant_table(payload["doc"]["codes"], payload["doc"]["scale"])
            )
            return
        table = payload["tok"] if "tok" in payload else payload
        model.tok.weight.copy_(_dequant_table(table["codes"], table["scale"]))
