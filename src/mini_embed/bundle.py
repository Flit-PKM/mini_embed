"""Ship bundle layout and model directory resolution for production CLI."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from mini_embed.infer import Embedder
from mini_embed.log import get_logger

log = get_logger("bundle")

_REQUIRED = ("config.json", "tokenizer.json", "weights.pt")
_OPTIONAL = ("ternary.pt", "embeddings_int8.pt", "bundle.json")


def resolve_model_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for env in ("FLIT_EMBED_MODEL_DIR", "MINI_EMBED_MODEL_DIR"):
        raw = os.environ.get(env)
        if raw:
            return Path(raw).expanduser().resolve()
    return Path("model").resolve()


def validate_model_dir(path: Path) -> None:
    path = path.resolve()
    missing = [name for name in _REQUIRED if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"model bundle incomplete at {path}; missing: {', '.join(missing)}. "
            "Set FLIT_EMBED_MODEL_DIR or place config.json, tokenizer.json, weights.pt in ./model"
        )


def read_bundle_meta(model_dir: Path) -> dict:
    bundle_path = model_dir / "bundle.json"
    if bundle_path.is_file():
        return json.loads(bundle_path.read_text(encoding="utf-8"))
    return {}


def public_model_id(checkpoint_meta: dict, model_dir: Path) -> str:
    bundle = read_bundle_meta(model_dir)
    name = bundle.get("model_id")
    if name:
        return str(name)
    return str(checkpoint_meta.get("model_id") or "")


def load_production_embedder(
    model_dir: Path | None = None, device: str = "cpu"
) -> tuple[Embedder, Path]:
    path = resolve_model_dir(model_dir)
    validate_model_dir(path)
    log.info("loading production bundle path=%s device=%s", path, device)
    embedder = Embedder.load(path, device=device)
    return embedder, path


def export_bundle(
    src: Path,
    dest: Path,
    *,
    model_id: str | None = None,
    model_version: str | None = None,
) -> Path:
    src = src.resolve()
    dest = dest.resolve()
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint missing config.json: {src}")
    dest.mkdir(parents=True, exist_ok=True)
    for name in _REQUIRED:
        shutil.copy2(src / name, dest / name)
    for name in _OPTIONAL:
        if name == "bundle.json":
            continue
        src_file = src / name
        if src_file.is_file():
            shutil.copy2(src_file, dest / name)
    bundle: dict = {}
    existing = src / "bundle.json"
    if existing.is_file():
        bundle = json.loads(existing.read_text(encoding="utf-8"))
    if model_id is not None:
        bundle["model_id"] = model_id
    if model_version is not None:
        bundle["model_version"] = model_version
    if bundle:
        (dest / "bundle.json").write_text(
            json.dumps(bundle, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    log.info("exported bundle %s -> %s", src, dest)
    return dest