#!/usr/bin/env bash
# 1-command start: runs the notebook's own cells on 1,797 small public digit images, on the CPU.
# Needs uv (https://docs.astral.sh/uv/), which fetches Python and the pinned packages itself.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
exec uv run --quiet --script demo.py
