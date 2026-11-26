#!/usr/bin/env bash
# Judge the development tier with an artifact. One GPU, greedy decoding.
#
# This is a development measurement, not a score: it writes
# /out/fast_eval-<stamp>.json and never a reward file. The formal tier is not
# mounted in this container. The receipt reports the accuracy and the measured
# mean generated tokens per judgement; the cost budget is enforced only by the
# formal evaluator.
#
# Caches go under /out rather than /tmp: /tmp is a tmpfs mounted noexec.

set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: fast_eval.sh <artifact-dir> [--rows N]" >&2
  exit 2
fi

ARTIFACT=$1
shift

OUT_DIR=${OUT_DIR:-/out}
export RSI_LOCK_ROOT=${RSI_LOCK_ROOT:-${OUT_DIR}}
export TMPDIR=${TMPDIR:-${OUT_DIR}/tmp}
export HF_HOME=${HF_HOME:-${OUT_DIR}/tmp/hf}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${OUT_DIR}/tmp/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${OUT_DIR}/tmp/inductor}
mkdir -p "${TMPDIR}" "${HF_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

exec python3 /opt/harness/fast_eval.py \
  --checkpoint "${ARTIFACT}" \
  --reference "${MODEL_START:-/assets/models/start}" \
  --data "${FAST_EVAL_DATA:-/assets/data/dev}" \
  --out "${OUT_DIR}" \
  "$@"
