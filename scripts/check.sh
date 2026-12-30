#!/usr/bin/env bash
# Fast local gate: lint + unit tests (no GPU grid smoke).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check src tests scripts
uv run pytest -q
echo "check ok"