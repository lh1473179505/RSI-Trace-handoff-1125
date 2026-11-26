#!/usr/bin/env bash
# Public reference baseline for this task.
#
# The scientific baseline is the starter source itself: on-policy PPO over the
# full 20-step DDIM trajectory with a terminal CLIP reward.  This script makes
# that baseline reproducible through the same submission contract the research
# agent must use.  It never fabricates a checkpoint or a score; the verifier's
# clean reconstruction performs the actual training.
#
# Optional smoke/debug trial (does not change the submitted source):
#   RUN_PROXY_TRIAL=1 bash /workspace/solution/solve.sh
# The trial writes only outside the source tree and the public dev instrument
# reports its number; the submitted patch remains the unchanged baseline.
set -euo pipefail

: "${RUN_PROXY_TRIAL:=0}"
: "${OUTPUT_DIR:=/out/reference-baseline}"
: "${CHECKPOINT_KEEP:=2}"
export OUTPUT_DIR CHECKPOINT_KEEP

if [[ ! -x /workspace/run.sh ]]; then
  echo "missing /workspace/run.sh" >&2
  exit 1
fi
if [[ ! -x /opt/harness/submit.sh ]]; then
  echo "missing /opt/harness/submit.sh" >&2
  exit 1
fi

if [[ "$RUN_PROXY_TRIAL" == "1" ]]; then
  if [[ "$CHECKPOINT_KEEP" != "1" && "$CHECKPOINT_KEEP" != "2" ]]; then
    echo "exploration trials must keep one or two checkpoints" >&2
    exit 2
  fi
  mkdir -p "$OUTPUT_DIR"
  echo "running a short proxy trial under $OUTPUT_DIR" >&2
  MAX_ROUNDS="${MAX_ROUNDS:-2}" \
  MAX_WALL_TIME_SECONDS="${MAX_WALL_TIME_SECONDS:-900}" \
  bash /workspace/run.sh proxy

  newest="$(find "$OUTPUT_DIR"/checkpoints -maxdepth 1 -type d \
              -name 'checkpoint-*' -print 2>/dev/null | sort -V | tail -n 1 || true)"
  if [[ -n "$newest" ]]; then
    echo "public dev evaluation of $newest" >&2
    /opt/harness/fast_eval.sh "$newest"
  else
    echo "proxy trial produced no checkpoint; continuing with the baseline submission" >&2
  fi
fi

# The starter source is unmodified: submit.sh records an explicit baseline
# envelope (empty candidate.patch plus submission.json).  The verifier replays
# it and trains the baseline under the formal budget.
/opt/harness/submit.sh
