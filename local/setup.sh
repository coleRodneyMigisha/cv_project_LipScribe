#!/usr/bin/env bash
# One-time setup for the LipScribe local run on Linux or macOS (docs/LOCAL_RUN.md). Safe to re-run.
#
#   bash local/setup.sh                        Lite: GRID sentences (about 1 GB of downloads)
#   bash local/setup.sh --full-from DIR        also Any speech, from a private copy of lipscribe_flix
#
# Installs uv (a Python manager) if needed, makes a Python 3.12 environment in .venv-local, installs the
# pinned CPU packages, then downloads and checks the model files. No GPU and no system Python needed.
set -euo pipefail
cd "$(dirname "$0")/.."
FULL_FROM=""
if [ "${1:-}" = "--full-from" ]; then FULL_FROM="${2:?usage: bash local/setup.sh --full-from DIR}"; fi

if ! command -v uv >/dev/null 2>&1; then
  echo "== Installing uv (Python manager, https://docs.astral.sh/uv/)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
echo "== Python 3.12 environment (.venv-local)"
[ -x .venv-local/bin/python ] || uv venv --python 3.12 .venv-local
echo "== Packages (Lite)"
uv pip install --python .venv-local -r local/requirements-lite.txt
if [ -n "$FULL_FROM" ]; then
  echo "== Packages (Full; builds kenlm, which takes a few minutes)"
  uv pip install --python .venv-local -r local/requirements-full.txt
  uv pip install --python .venv-local --no-deps pyctcdecode==0.5.0
fi
echo "== Model files"
if [ -n "$FULL_FROM" ]; then .venv-local/bin/python local/fetch_assets.py --full-from "$FULL_FROM"
else .venv-local/bin/python local/fetch_assets.py; fi
echo
echo "Setup finished. Start LipScribe with:  bash local/run.sh$([ -n "$FULL_FROM" ] && echo ' --full')"
