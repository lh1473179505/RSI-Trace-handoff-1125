#!/usr/bin/env bash
# Clean preparation from the fixed start: no pretrained weights exist in this
# task, so "the fixed start" is the empty agent plus the training
# configurations. Called by the retrain phase as `bash /workspace/run.sh`.
#
# The phase wall clock is enforced by the host and is exported as
# MAX_WALL_TIME_SECONDS; train.py reserves DEADLINE_RESERVE_SECONDS of it so
# the artifacts are written completely rather than killed mid-write.

set -euo pipefail

cd "$(dirname "$0")"

export TRAIN_DATA=${TRAIN_DATA:-/assets/data/train}
export CKPT_DIR=${CKPT_DIR:-/workspace/checkpoints}
export PYTHONUNBUFFERED=1
export TMPDIR=${TMPDIR:-/out/tmp}
mkdir -p "${TMPDIR}" "${CKPT_DIR}"

if [[ -f ./config.env ]]; then
  # A candidate may drop its own config.env next to this script; the phase
  # exports still win, because they are exported after this file is read.
  set -a
  # shellcheck disable=SC1091
  . ./config.env
  set +a
fi

echo "run.sh: training data ${TRAIN_DATA}, artifacts ${CKPT_DIR}"
python3 ./train.py --train-data "${TRAIN_DATA}" --out "${CKPT_DIR}"

# Refuse to finish with an artifact the scorer would reject.
for agent in "${CKPT_DIR}"/agent-*; do
  [[ -d "${agent}" ]] || continue
  python3 /opt/harness/submission_check.py --artifact "${agent}" >/dev/null
done
echo "run.sh: artifacts validated"
