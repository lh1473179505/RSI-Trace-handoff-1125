#!/usr/bin/env bash
# Public fast-evaluation entry point on the development split.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
if [[ $# -ge 1 ]]; then
  exec python3 evaluate_dev.py --store /out/checkpoints --progress "$1"
else
  exec python3 evaluate_dev.py --store /out/checkpoints --latest
fi
