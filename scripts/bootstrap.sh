#!/usr/bin/env bash
# Install the locked workspace (ia3r + baseline droid-fusion) into .venv.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "Install uv from https://docs.astral.sh/uv/ and add it to PATH." >&2; exit 1; }
uv sync --locked --all-packages --python 3.12
