#!/usr/bin/env bash
# Measure an agent artifact on the published development configurations.
#
# This is a development measurement, not a score: it writes
# /out/fast_eval-<stamp>.json and never a reward file. The formal
# configurations are not mounted in this container.
#
# Caches and temporary files go under /out rather than /tmp: /tmp is a tmpfs
# mounted noexec.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: fast_eval.sh <agent-dir-or-parent> [--combos N] [--seeds N] [--budget-steps N]" >&2
  exit 2
fi

ARTIFACT=$1
shift

OUT_DIR=${OUT_DIR:-/out}
export RSI_LOCK_ROOT=${RSI_LOCK_ROOT:-${OUT_DIR}}
export TMPDIR=${TMPDIR:-${OUT_DIR}/tmp}
mkdir -p "${TMPDIR}"

exec python3 /opt/harness/fast_eval.py \
  --artifact "${ARTIFACT}" \
  --data "${FAST_EVAL_DATA:-/assets/data/dev}" \
  --out "${OUT_DIR}" \
  "$@"
