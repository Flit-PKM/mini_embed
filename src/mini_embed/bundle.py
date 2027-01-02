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
_BUNDLE_README = "README.md"
_RUNTIME_MODULES = (
    "__init__.py",
    "bundle.py",
    "checkpoint.py",
    "chunking.py",
    "config.py",
    "infer.py",
    "log.py",
    "model.py",
    "pipeline.py",
    "serve.py",
    "tokenizer.py",
)
_REQUIREMENTS = "numpy>=2.0\ntorch>=2.9\n"
_EMBED_PY = '''\
"""Run this bundle: python embed.py index-note|embed-query ..."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FLIT_EMBED_MODEL_DIR", str(ROOT))

from mini_embed.serve import main

if __name__ == "__main__":
    main()
'''


def render_bundle_readme(dest: Path, meta: dict, bundle: dict) -> str:
    cfg = meta.get("config") or {}
    public_id = str(bundle.get("model_id") or meta.get("model_id") or dest.name)
    version = bundle.get("model_version")
    version_line = f"\n- **Version:** `{version}`" if version is not None else ""
    dim = int(cfg.get("dim") or 0)
    max_len = int(cfg.get("max_len") or 0)
    n_layers = cfg.get("n_layers")
    layers_line = f"\n- **Layers:** {n_layers}" if n_layers else ""
    ternary_line = (
        "\n- **Quantized weights:** `ternary.pt`"
        if (dest / "ternary.pt").is_file()
        else ""
    )

    return f"""# {public_id}

Dense text embedder. Vectors are **L2-normalized**.
Use **cosine similarity** (dot product).

## Model

- **Public id:** `{public_id}`{version_line}
- **Output dimension:** {dim}{layers_line}
- **Max tokens per chunk/query:** {max_len}
- **Weights:** `weights.pt`{ternary_line}

## Bundle contents

| Path | Purpose |
|------|---------|
| `config.json` | Model config |
| `tokenizer.json` | Tokenizer (must match at embed time) |
| `weights.pt` | Encoder weights |
| `bundle.json` | Product `model_id` / `model_version` |
| `mini_embed/` | Inference runtime |
| `embed.py` | CLI entrypoint |
| `requirements.txt` | Python packages to install (`torch`, `numpy`) |
| `README.md` | This file |

## Install

Python 3.11+. From this directory:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

PyTorch is installed from PyPI for this machine (CPU or GPU). It is not stored
in the bundle because the wheel is platform-specific.

CPU inference is the default (`--device cpu`).

## Embed a note

Long notes use sentence windows (up to `{max_len}` tokens): each chunk is one
sentence plus the sentence before and after it. The title appears only in the
first window; title and body are composed as `title\\n\\nbody`.
See `CHUNKING.md` in the source repo for policy details.

```bash
.venv/bin/python embed.py index-note \\
  --title "My note" \\
  --body "Long body text..."
```

Stdout is one JSON object. Each `chunks[].embedding` is a list of `{dim}` floats.
`start` / `end` are 0-based character offsets into the composed note
(`title\\n\\nbody`); `end` is exclusive, so the chunk text is `note[start:end]`.
`centre_start` / `centre_end` mark the centre sentence inside that window.
Long notes produce multiple chunks (`ordinal` 0, 1, …). Sample (embedding truncated):

```json
{{
  "model_id": "{public_id}",
  "dimension": {dim},
  "metric": "cosine",
  "normalized": true,
  "chunks": [
    {{
      "ordinal": 0,
      "text": "My note\\n\\nLong body text...",
      "start": 0,
      "end": 26,
      "centre_start": 9,
      "centre_end": 26,
      "embedding": [0.0369, -0.0256, 0.0049, ...]
    }}
  ]
}}
```

## Embed a query

```bash
.venv/bin/python embed.py embed-query \\
  --text "what is the capital of France"
```

Stdout is one JSON object. `embedding` is a list of `{dim}` floats.
Sample (embedding truncated):

```json
{{
  "model_id": "{public_id}",
  "dimension": {dim},
  "metric": "cosine",
  "normalized": true,
  "embedding": [-0.0058, 0.0183, 0.0077, ...]
}}
```

## Python API

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # this bundle directory
sys.path.insert(0, str(ROOT))

from mini_embed.bundle import load_production_embedder
from mini_embed.pipeline import embed_query, index_note

embedder, root = load_production_embedder(ROOT, device="cpu")

note = index_note(embedder, root, title="Title", body="Body...")
query = embed_query(embedder, root, text="query phrase")
```
"""


def write_bundle_readme(dest: Path, meta: dict, bundle: dict) -> Path:
    path = dest / _BUNDLE_README
    path.write_text(render_bundle_readme(dest, meta, bundle), encoding="utf-8")
    log.info("export wrote %s", path)
    return path


def write_runtime(dest: Path) -> None:
    src_pkg = Path(__file__).resolve().parent
    pkg = dest / "mini_embed"
    pkg.mkdir(parents=True, exist_ok=True)
    for name in _RUNTIME_MODULES:
        shutil.copy2(src_pkg / name, pkg / name)
        log.info("export copied mini_embed/%s", name)
    (dest / "requirements.txt").write_text(_REQUIREMENTS, encoding="utf-8")
    (dest / "embed.py").write_text(_EMBED_PY, encoding="utf-8")
    log.info("export wrote requirements.txt and embed.py")


def resolve_model_dir(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser().resolve()
    for env in ("FLIT_EMBED_MODEL_DIR", "MINI_EMBED_MODEL_DIR"):
        raw = os.environ.get(env)
        if raw:
            return Path(raw).expanduser().resolve()
    cwd = Path.cwd()
    if (cwd / "config.json").is_file() and (cwd / "weights.pt").is_file():
        return cwd.resolve()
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
    log.info(
        "export start src=%s dest=%s model_id=%s model_version=%s",
        src,
        dest,
        model_id,
        model_version,
    )
    if not (src / "config.json").is_file():
        raise FileNotFoundError(f"checkpoint missing config.json: {src}")
    dest.mkdir(parents=True, exist_ok=True)
    for name in _REQUIRED:
        shutil.copy2(src / name, dest / name)
        log.info("export copied %s", name)
    for name in _OPTIONAL:
        if name == "bundle.json":
            continue
        src_file = src / name
        if src_file.is_file():
            shutil.copy2(src_file, dest / name)
            log.info("export copied %s", name)
    bundle: dict = {}
    existing = src / "bundle.json"
    if existing.is_file():
        bundle = json.loads(existing.read_text(encoding="utf-8"))
        log.info("export loaded existing bundle.json from %s", existing)
    if model_id is not None:
        bundle["model_id"] = model_id
    if model_version is not None:
        bundle["model_version"] = model_version
    meta = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if bundle:
        (dest / "bundle.json").write_text(
            json.dumps(bundle, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        log.info("export wrote bundle.json %s", bundle)
    write_runtime(dest)
    write_bundle_readme(dest, meta, bundle)
    log.info("exported bundle %s -> %s", src, dest)
    return dest