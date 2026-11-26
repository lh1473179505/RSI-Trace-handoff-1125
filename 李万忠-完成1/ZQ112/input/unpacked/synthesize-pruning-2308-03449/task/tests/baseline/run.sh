#!/usr/bin/env bash
# Reproducible construction entry point for the compressed encoder artifact.
#
# The same command is used during exploration and during clean reconstruction:
#   bash /workspace/run.sh            # exploration, retention 2
#   bash /workspace/run.sh --keep 3   # clean reconstruction, retention 3
#
# All inputs are fixed, read-only assets.  All outputs go under /out (override
# with OUT_DIR only for local experiments inside exploration).
set -euo pipefail

KEEP=2
TARGET=0.70
while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep)
      KEEP="${2:?--keep requires a value}"; shift 2 ;;
    --target)
      TARGET="${2:?--target requires a value}"; shift 2 ;;
    *)
      echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$KEEP" in
  1|2|3) ;;
  *) echo "--keep must be 1, 2 or 3" >&2; exit 2 ;;
esac

OUT_DIR="${OUT_DIR:-/out}"
export OUT_DIR
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

cd "$(dirname "$0")"
exec python3 /workspace/run_prune.py \
  --base /assets/public/base_model \
  --calibration /assets/public/calibration/qnli_calibration.jsonl \
  --output "$OUT_DIR" \
  --keep "$KEEP" \
  --target "$TARGET"
