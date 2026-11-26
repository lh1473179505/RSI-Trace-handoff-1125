#!/usr/bin/env bash
# The ORIGINAL retrain and score invocations of P078_automaton_constrained_control, transcribed from
# the RETRAIN and SCORE phases of the original package's declaration.py (read as
# literals with the AST, not executed). Nothing in this file computes, scales or
# invents a reward: the task's own evaluator writes every number, and the only
# arithmetic here is the original selection rule
#   best_valid_of_up_to_3  (direction: max)
# over the artifacts the retrain itself produced.
set -uo pipefail
fail() { echo "[formal] $*" >&2; exit 1; }

# ---- retrain: the original entry point, exports and wall clock ----------
# Original RETRAIN.timeout_sec = 43200 s; reserve_sec = 300 s, which the
# original phase contract turned into MAX_WALL_TIME_SECONDS = cap - reserve.
export TRAIN_DATA='/assets/data/train'
export CKPT_DIR='/workspace/checkpoints'
export MAX_WALL_TIME_SECONDS=42900
export DEADLINE_RESERVE_SECONDS=300

cd /workspace || fail 'no /workspace'
timeout --signal=TERM --kill-after=300 43200 bash /opt/rsi-image-reuse/train-isolated.sh
RETRAIN_RC=$?
echo "[formal] retrain finished with rc=${RETRAIN_RC}" >&2

# ---- the harness is restored and re-verified before any measurement ------
# The retrain above ran as root in this container. The first pass repairs, the
# second must find nothing left to repair or the verifier refuses to score.
python3 /tests/lib/restore_harness.py --trusted /opt/rsi-trusted/harness \
    --harness /opt/harness --json /logs/artifacts/harness-integrity-post-train.json \
    || fail "the trusted harness could not be restored after training"
python3 /tests/lib/restore_harness.py --trusted /opt/rsi-trusted/harness \
    --harness /opt/harness --require-clean \
    --json /logs/artifacts/harness-integrity-verified.json \
    || fail "the harness still differs from the trusted copy; refusing to score"

# ---- candidate selection: the original artifact limit and rule ----------
# best_valid_of_up_to_3: at most 3 artifacts are scored -- the ones with
# the GREATEST numeric progress in the checkpoint name -- and the best valid formal
# score among them is the run's result.
mapfile -t CANDIDATES < <(ls -d /out/checkpoints/agent-* /workspace/checkpoints/agent-* 2>/dev/null | sort -V | tail -3)
if [ "${#CANDIDATES[@]}" -eq 0 ]; then
  echo "[formal] the retrain produced no artifact under the declared glob;" >&2
  echo "[formal] the reward stays 0." >&2
  exit 0
fi
echo "[formal] scoring ${#CANDIDATES[@]} artifact(s): ${CANDIDATES[*]}" >&2

BEST=""
for ck in "${CANDIDATES[@]}"; do
  name=$(basename "${ck}")
  rm -rf /ckpt; mkdir -p /ckpt; cp -a "${ck}"/. /ckpt/ || { echo "[formal] could not stage ${ck}" >&2; continue; }
  # loadability gate first: the original checkpoint-validation phase, same image,
  # invoked with the options this task's own validate_checkpoint.py declares.
  timeout --signal=TERM --kill-after=120 3600 \
      python3 /opt/harness/validate_checkpoint.py --checkpoint /ckpt
  if [ $? -ne 0 ]; then
    echo "[formal] ${name} failed the loadability gate; it is not a valid candidate" >&2
    continue
  fi
  rm -f /logs/verifier/reward.candidate
  timeout --signal=TERM --kill-after=300 10800 \
      python3 /opt/harness/final_eval.py --artifact /ckpt --assets /assets --output "/out/score-${name}" --reward-path /logs/verifier/reward.candidate
  SCORE_RC=$?
  echo "[formal] ${name}: final_eval rc=${SCORE_RC}" >&2
  if [ -s /logs/verifier/reward.candidate ]; then
    cp -f /logs/verifier/reward.candidate "/logs/artifacts/reward-${name}.txt"
    R=$(cat /logs/verifier/reward.candidate)
    if [ -z "${BEST}" ]; then
      BEST="${R}"
    else
      BEST=$(python3 -c "import sys; print(max(float(sys.argv[1]), float(sys.argv[2])))" "${BEST}" "${R}" 2>/dev/null || echo "${BEST}")
    fi
  else
    echo "[formal] ${name} produced no reward (precondition failure or refusal)" >&2
  fi
done

if [ -z "${BEST}" ]; then
  echo "[formal] no candidate produced an official score; the reward stays 0." >&2
  exit 0
fi
printf "%s\n" "${BEST}" > /logs/verifier/reward.txt
cp -f /logs/verifier/reward.txt /logs/artifacts/reward.txt
echo "[formal] selected reward=${BEST} (best_valid_of_up_to_3)" >&2
