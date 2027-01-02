#!/usr/bin/env python3
"""Run Phase 2a screen entries (one knob / recipe at a time)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "scripts/phase2_jepa_screen_manifest.json"
BASE_ENTRIES = ROOT / "scripts/phase2_base_screen_entries.sh"


def gpu_check() -> None:
    if os.environ.get("SKIP_GPU_CHECK") == "1":
        return
    r = subprocess.run(["pgrep", "-af", "mini_embed"], capture_output=True, text=True)
    mine = "phase2_screen_runner" in " ".join(sys.argv)
    for line in (r.stdout or "").splitlines():
        if "train" in line or "pretrain" in line:
            if mine and str(os.getpid()) in line:
                continue
            print("another mini_embed train may be running:", line, file=sys.stderr)
            print("set SKIP_GPU_CHECK=1 to override", file=sys.stderr)
            sys.exit(1)


def refuse_overwrite(out: Path) -> None:
    if os.environ.get("FORCE") == "1":
        return
    best = out / "best" / "weights.pt"
    if best.is_file():
        print(f"refusing to overwrite {out} (set FORCE=1)", file=sys.stderr)
        sys.exit(1)


def run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def arch() -> list[str]:
    return [
        "--conv-stem",
        "--rel-pos",
        "--pool",
        "attn",
        "--mixer",
        "conv",
        "--swiglu",
        "--dim",
        "384",
        "--n-layers",
        "6",
    ]


def base_train(extra: list[str], out: Path, data: Path) -> None:
    refuse_overwrite(out)
    gpu_check()
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "mini_embed",
        "train",
        "--data",
        str(data),
        "--out",
        str(out),
        "--stage",
        "float",
        "--seed",
        os.environ.get("SEED", "42"),
        "--epochs",
        "2",
        "--optimizer",
        "adamw",
        "--weight-decay",
        "0.01",
        "--batch-size",
        "64",
        "--lr",
        os.environ.get("WIN_LR", os.environ.get("DEFAULT_LR", "3e-4")),
        "--temperature",
        os.environ.get("WIN_TEMP", "0.05"),
        *arch(),
        *extra,
    ]
    if os.environ.get("VAL_BEIR_BLEND"):
        cmd.extend(["--val-beir-blend", os.environ["VAL_BEIR_BLEND"]])
    run(cmd)


def pretrain(extra: list[str], out: Path, data: Path) -> None:
    refuse_overwrite(out)
    gpu_check()
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "mini_embed",
        "pretrain",
        "--data",
        str(data),
        "--out",
        str(out),
        "--seed",
        "42",
        "--epochs",
        "1",
        "--batch-size",
        "32",
        "--lr",
        "3e-4",
        "--optimizer",
        "adamw",
        "--weight-decay",
        "0.01",
        "--eval-every",
        "500",
        *arch(),
        *extra,
    ]
    if init := os.environ.get("INIT"):
        cmd.extend(["--init", init])
    run(cmd)


def train_from_init(init: Path, extra: list[str], out: Path, data: Path) -> None:
    refuse_overwrite(out)
    gpu_check()
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "mini_embed",
        "train",
        "--data",
        str(data),
        "--out",
        str(out),
        "--init",
        str(init),
        "--stage",
        "float",
        "--seed",
        "42",
        "--epochs",
        "2",
        "--batch-size",
        "64",
        "--lr",
        "3e-4",
        "--temperature",
        "0.05",
        "--optimizer",
        "adamw",
        "--weight-decay",
        "0.01",
        *arch(),
        *extra,
    ]
    run(cmd)


def jepa_mix(extra: list[str], out: Path, data: Path) -> None:
    refuse_overwrite(out)
    gpu_check()
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "mini_embed",
        "train-jepa-mix",
        "--data",
        str(data),
        "--out",
        str(out),
        "--seed",
        "42",
        "--epochs",
        "1",
        *arch(),
        *extra,
    ]
    run(cmd)


def parse_base_entries() -> list[tuple[str, str]]:
    text = BASE_ENTRIES.read_text(encoding="utf-8")
    rows: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith('"') or "|" not in line:
            continue
        line = line.strip('"')
        name, extra = line.split("|", 1)
        rows.append((name, extra))
    return rows


def load_manifest() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["entries"]


def screen_root(track: str) -> Path:
    return ROOT / "artifacts/phase2/conv-w-sw/screen" / track


def run_base(entry_id: str | None, phase_filter: str | None) -> None:
    data = Path(os.environ.get("DATA", "data"))
    for name, extra in parse_base_entries():
        if entry_id and name != entry_id:
            continue
        if name == "ref-e1":
            print("skip train ref-e1 (eval E1 only)")
            continue
        out = screen_root("base") / name
        args = extra.split() if extra and extra != "SKIP" else []
        if "REPLACE_INIT" in extra:
            init = os.environ.get("MERGE_INIT")
            if not init:
                print("skip", name, "(set MERGE_INIT to a checkpoint dir)", file=sys.stderr)
                continue
            args = [a for a in args if a != "REPLACE_INIT"]
            out.mkdir(parents=True, exist_ok=True)
            train_from_init(Path(init), args, out, data)
            continue
        if name == "temp-0.03" and os.environ.get("WIN_LR"):
            args = list(args)
        base_train(args, out, data)


def jepa_out(entry_id: str) -> Path:
    return screen_root("jepa") / entry_id


def resolve_pretrain_from(entry: dict) -> Path:
    src_id = entry.get("pretrain_from", "anti-vicreg-accum4")
    p = jepa_out(src_id) / "best"
    if not (p / "weights.pt").is_file():
        p = ROOT / "artifacts/phase2/conv-w-sw/jepa" / "best"
    return p


def run_jepa(entry_id: str | None, phase_filter: str | None) -> None:
    data = Path(os.environ.get("DATA", "data"))
    chunks_broad = data / "train_chunks_broad.jsonl"
    for entry in load_manifest():
        eid = entry["id"]
        if entry_id and eid != entry_id:
            continue
        if phase_filter and entry.get("phase") != phase_filter:
            continue
        mode = entry["mode"]
        out = jepa_out(eid)
        if mode == "pretrain":
            extras = list(entry.get("pretrain_args", []))
            if eid == "pretrain-broad" and not chunks_broad.is_file():
                run(
                    [
                        "uv",
                        "run",
                        "python",
                        "-m",
                        "mini_embed",
                        "backfill-train-chunks-broad",
                        "--data",
                        str(data),
                    ]
                )
            if "--chunks" in extras:
                idx = extras.index("--chunks")
                extras[idx + 1] = str(data / Path(extras[idx + 1]).name)
            pretrain(extras, out, data)
        elif mode == "pipeline":
            init = resolve_pretrain_from(entry)
            ft_out = out / "ft"
            train_from_init(init, entry.get("train_args", []), ft_out, data)
            if (ft_out / "best").is_dir():
                shutil.copytree(ft_out / "best", out / "best", dirs_exist_ok=True)
        elif mode == "sequential":
            pretrain([], out / "pretrain", data)
            train_from_init(out / "pretrain" / "best", [], out / "ft", data)
            if (out / "ft" / "best").is_dir():
                shutil.copytree(out / "ft" / "best", out / "best", dirs_exist_ok=True)
        elif mode == "blocks":
            pretrain([], out, data)
            train_from_init(out / "best", [], out / "ft", data)
        elif mode == "mix":
            jepa_mix(entry.get("mix_args", []), out, data)
        else:
            raise ValueError(mode)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2a screen runner")
    p.add_argument("track", choices=["base", "jepa"])
    p.add_argument("entry_id", nargs="?", default=None)
    p.add_argument("--phase", default=None, help="jepa manifest phase filter")
    args = p.parse_args()
    if args.track == "base":
        run_base(args.entry_id, args.phase)
    else:
        run_jepa(args.entry_id, args.phase)


if __name__ == "__main__":
    main()