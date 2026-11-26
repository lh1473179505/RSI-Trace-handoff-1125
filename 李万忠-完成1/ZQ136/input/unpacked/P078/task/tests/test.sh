#!/usr/bin/env bash
# Container B for P078_automaton_constrained_control: the ONE formal container, retrain then score.
#
# Lifecycle of this task as a single Harbor task:
#   A  the agent explores for 14400 s in the task image. When it stops, Harbor runs
#      the collect hook, which exports ONLY a unified diff of /workspace.
#   A is destroyed. No weights, no receipts and no evaluation output cross.
#   B  this container: a pristine /workspace from the image, the candidate patch
#      applied to it, a FULL FRESH retrain from the original fixed inputs for at
#      most 43200 s, then the task's own trusted final evaluator.
#
# ACCEPTED DEVIATION, stated rather than implied: the original package ran
# retrain and score as two separate containers with different mounts. Here they
# run sequentially in B, so the sealed tier is mounted in the same container
# that ran the candidate's training code, and /out is writable throughout. The
# scoring code, the metric, the tier, the artifact limit and the selection rule
# are the original ones; the isolation is NOT equivalent and this package does
# not claim it is. tests/lib/restore_harness.py detects and repairs harness
# tampering and refuses to score if anything still differs.
set -uo pipefail

mkdir -p /logs/verifier /logs/artifacts /out
echo 0 > /logs/verifier/reward.txt          # refusal is the default, never a pass

fail() { echo "[formal] $*" >&2; exit 1; }

# 1. The external assets. They are platform mounts, not image content; this
#    check names every missing path instead of failing deep inside the trainer.
python3 /tests/lib/asset_check.py --phase formal \
    --json /logs/artifacts/formal-asset-presence.json \
    || fail "the external assets of P078_automaton_constrained_control are not mounted; see the report above"

# 2. The trusted harness, before anything of the candidate runs.
python3 /tests/lib/restore_harness.py --trusted /opt/rsi-trusted/harness \
    --harness /opt/harness --json /logs/artifacts/harness-integrity-pre-train.json \
    || fail "the trusted harness could not be restored"

# 3. The candidate. Harbor re-materialises the collected artifacts of container A
#    at the same path they were written to; the other two are accepted so a host
#    that stages the patch differently still works.
PATCH=""
REPORT=""
for candidate in /logs/artifacts/candidate.patch /artifacts/candidate.patch /patch/candidate.patch; do
  if [ -f "${candidate}" ]; then PATCH="${candidate}"; break; fi
done
for candidate in /logs/artifacts/candidate-patch-export.json /artifacts/candidate-patch-export.json; do
  if [ -f "${candidate}" ]; then REPORT="${candidate}"; break; fi
done

if [ -z "${PATCH}" ] && [ -z "${REPORT}" ]; then
  echo "[formal] no candidate.patch and no export report were submitted:" >&2
  echo "[formal] there is no candidate to retrain. The reward stays 0." >&2
  exit 0
fi

if [ -n "${PATCH}" ] && [ -s "${PATCH}" ]; then
  python3 /tests/lib/patchkit.py apply --patch "${PATCH}" --target /workspace \
      --report /logs/artifacts/candidate-patch-apply.json \
      || fail "candidate.patch does not apply to the pristine baseline workspace"
else
  echo "[formal] the exported patch is empty: the submitted candidate IS the shipped" >&2
  echo "[formal] baseline recipe, and that is what will be retrained and scored." >&2
fi

# 4. The original retrain and the original scoring, in that order.
bash /tests/run_formal.sh
rc=$?
echo "[formal] reward.txt = $(cat /logs/verifier/reward.txt 2>/dev/null || echo '<none>')" >&2
exit "${rc}"
