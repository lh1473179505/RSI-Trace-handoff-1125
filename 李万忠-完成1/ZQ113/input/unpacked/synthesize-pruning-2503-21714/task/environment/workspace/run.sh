#!/usr/bin/env bash
# Formal construction entrypoint.  The verifier applies the submitted source
# patch to a fresh copy of this workspace and invokes exactly this script.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUTPUT_DIR:-/out}"
# The verifier sets MAX_WALL_TIME_SECONDS for the 12-hour reconstruction; the
# exploration environment does not.  Use 1-2 retained checkpoints for quick
# exploration and 3 for clean reconstruction unless the caller overrides.
if [ -n "${RETENTION_KEEP:-}" ]; then
    KEEP="$RETENTION_KEEP"
elif [ -n "${MAX_WALL_TIME_SECONDS:-}" ]; then
    KEEP=3
else
    KEEP=2
fi
mkdir -p "$OUT"
python3 "$HERE/baseline.py" \
    --output "$OUT" \
    --ratio "${SPARSITY:-0.70}" \
    --keep "$KEEP" \
    --progress "${FINAL_PROGRESS:-100}"
