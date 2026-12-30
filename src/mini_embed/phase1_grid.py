"""Phase 1 grid entries (keep in sync with scripts/phase1_grid_entries.sh)."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_ENTRIES_FILE = _REPO / "scripts" / "phase1_grid_entries.sh"
_ENTRY_RE = re.compile(r'^\s*"([^|]+)\|(.*)"\s*$')

# Train-only flags ignored by architecture smoke (values skipped after flag).
_SMOKE_SKIP_FLAGS = frozenset({"--data", "--batch-size", "--temperature", "--epochs", "--out"})


def load_phase1_entries() -> list[tuple[str, str]]:
    if not _ENTRIES_FILE.is_file():
        raise FileNotFoundError(_ENTRIES_FILE)
    out: list[tuple[str, str]] = []
    for line in _ENTRIES_FILE.read_text(encoding="utf-8").splitlines():
        m = _ENTRY_RE.match(line)
        if m:
            out.append((m.group(1), m.group(2)))
    if not out:
        raise RuntimeError(f"no grid entries parsed from {_ENTRIES_FILE}")
    return out


def arch_argv_for_smoke(extra: str) -> list[str]:
    """CLI argv for smoke-train / cfg (drops recipe-only flags)."""
    parts = shlex.split(extra) if extra.strip() else []
    argv: list[str] = []
    skip_next = False
    for part in parts:
        if skip_next:
            skip_next = False
            continue
        if part in _SMOKE_SKIP_FLAGS:
            skip_next = True
            continue
        argv.append(part)
    return argv