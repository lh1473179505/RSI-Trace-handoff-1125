#!/usr/bin/env bash
# Train the current source tree and publish frozen candidates under /out.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
CONFIG="${CONFIG:-config.json}"
# Exploration normally keeps 1-2 checkpoints; formal reconstruction sets 3.
export CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-2}"
exec python3 train.py --config "$CONFIG" "$@"
