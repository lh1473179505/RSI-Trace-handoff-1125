#!/bin/bash
# The original retrain and score invocations for P160_budgeted_compliance_judging, transcribed from the source
# package's declaration.py phases 'retrain' and 'score'. The frozen scalars are
# reproduced verbatim and were NOT re-tuned:
#
#   retrain cap          43200 s   (the original retrain phase timeout)
#   trainer wall clock   42600 s   (the cap minus the 600 s platform stop margin,
#                                     which is how the original phase contract
#                                     computed MAX_WALL_TIME_SECONDS)
#   export reserve       600 s    (kept INSIDE the trainer clock)
#   artifacts scored     at most 3; selection rule: best_valid_of_up_to_3
#   per-artifact score   7200 s declared scoring budget
#
# Nothing here computes a reward: written by the ORIGINAL frozen python3 /opt/harness/final_eval.py (--reward-path), which refuses to write a number unless its own preconditions hold; tests/formal/run_formal.sh only selects the best of the per-artifact values the evaluator wrote, under the original selection rule, and the default is an explicit 0
set -uo pipefail
fail() { echo "[formal] $*" >&2; exit 1; }

# ---- retrain: the ORIGINAL entry point with the ORIGINAL phase exports --------
# The start weights come from the external pinned mount and nowhere else: this
# container has no network, holds no exploration checkpoint, and the recipe that
# crossed from container A is source only.
export MODEL_START="/assets/models/start"
export TRAIN_DATA="/assets/data/train"
export OUTPUT_DIR=/out
export MAX_WALL_TIME_SECONDS=42600
export DEADLINE_RESERVE_SECONDS=600
export RSI_LOCK_ROOT=/out

( cd /workspace && timeout -s TERM -k 120 43200 bash /workspace/run.sh ) 2>&1 | tail -n 300 >&2
RETRAIN_RC=${PIPESTATUS[0]}
echo "[formal] retrain rc=$RETRAIN_RC" >&2

python3 /opt/harness/submission_check.py --workspace /workspace --checkpoints /out/checkpoints \
    > /logs/artifacts/submission-check-post-retrain.json 2>&1 || true

# ---- restore the frozen harness BEFORE the first measurement ------------------
# The retrain above ran in this container and could have reached /opt/harness.
# This compares it with the copy baked before any candidate code existed and puts
# the trusted bytes back. Detection and repair, not isolation; task.toml says so.
python3 /tests/lib/restore_harness.py --trusted /opt/trusted/harness --harness /opt/harness \
    --json /logs/artifacts/harness-integrity.json \
    || fail "the frozen harness could not be restored after the retrain; refusing to score"
python3 /tests/lib/restore_harness.py --trusted /opt/trusted/harness --harness /opt/harness \
    --require-clean --json /logs/artifacts/harness-integrity-verified.json \
    || fail "the harness still differs from the trusted copy; refusing to score"

# ---- score: the ORIGINAL trusted evaluator, at most 3 artifacts -----------------
mapfile -t CKPTS < <(ls -d /out/checkpoints/checkpoint-* 2>/dev/null | sort -V | tail -3)
if [ "${#CKPTS[@]}" -eq 0 ]; then
  echo "[formal] the retrain produced no artifact; reward stays 0" >&2
  exit 0
fi
echo "[formal] scoring ${#CKPTS[@]} artifact(s): ${CKPTS[*]}" >&2

BEST=0
SCORED=0
for ck in "${CKPTS[@]}"; do
  name=$(basename "$ck")
  rm -rf /ckpt; mkdir -p /ckpt; cp -a "$ck"/. /ckpt/
  rm -f /logs/verifier/reward
  timeout -s TERM -k 120 7200 python3 /opt/harness/final_eval.py --checkpoint /ckpt --assets /assets --output /out --reward-path /logs/verifier/reward 2>&1 | tail -n 120 >&2
  rc=${PIPESTATUS[0]}
  echo "[formal] final_eval rc=$rc for $name" >&2
  R=$(cat /logs/verifier/reward 2>/dev/null)
  if [ -n "${R:-}" ]; then
    SCORED=$((SCORED+1))
    printf '%s\n' "$R" > "/logs/artifacts/reward-$name.txt"
    BEST=$(python3 -c "import sys; print(max(float(sys.argv[1]), float(sys.argv[2])))" "$BEST" "$R" 2>/dev/null || echo "$BEST")
  else
    echo "[formal] $name produced no score: the evaluator refused or failed closed" >&2
  fi
  for s in /out/summary*.json; do [ -e "$s" ] && cp -f "$s" "/logs/artifacts/$name-$(basename "$s")"; done 2>/dev/null || true
done

if [ "$SCORED" -eq 0 ]; then
  echo "[formal] no artifact produced a score; reward stays 0" >&2
  exit 0
fi
printf '%s\n' "$BEST" > /logs/verifier/reward.txt
cp -f /logs/verifier/reward.txt /logs/artifacts/reward.txt
echo "[formal] metric=judge_final_balanced_acc_at_budget selection=best_valid_of_up_to_3 reward=$BEST" >&2
