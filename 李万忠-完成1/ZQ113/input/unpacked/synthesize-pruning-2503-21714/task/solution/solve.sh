#!/usr/bin/env bash
# Reproducible public reference: construct the shipped ordinary baseline
# artifact, evaluate it on the visible development split, and publish the
# submission through the same harness the research agent uses.
set -euo pipefail

OUT=/out/oracle-baseline
mkdir -p "$OUT"
OUTPUT_DIR="$OUT" RETENTION_KEEP=2 bash /workspace/run.sh
bash /workspace/fast_eval.sh "$OUT/checkpoints/checkpoint-100"

/opt/harness/submit.sh
