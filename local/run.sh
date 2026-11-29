#!/usr/bin/env bash
# Start LipScribe on this computer (Linux or macOS) and open http://localhost:8800. Ctrl+C stops it.
#   bash local/run.sh            Lite: GRID sentences
#   bash local/run.sh --full     also Any speech (after setup with --full-from)
cd "$(dirname "$0")/.." || exit 1
[ -x .venv-local/bin/python ] || { echo "Run the setup first: bash local/setup.sh"; exit 1; }
exec .venv-local/bin/python local/run.py "$@"
