#!/usr/bin/env bash
# Oracle solution for P078_automaton_constrained_control: submit the SHIPPED baseline recipe UNCHANGED.
#
# That is a real, valid candidate -- an empty diff over /workspace -- and not a
# fabricated result: the formal container will retrain exactly the baseline this
# image ships and score whatever it produces. It exists to exercise the
# environment, the transfer and the verifier end to end, not to demonstrate a
# good score.
set -euo pipefail

cd /workspace
ls -la /workspace >&2

# The same exporter Harbor runs as its collect hook. Running it here means the
# oracle path and the agent path submit through identical code.
python3 /opt/harbor/patchkit.py export \
  --baseline /opt/harbor/baseline-workspace \
  --workspace /workspace \
  --patch /logs/artifacts/candidate.patch \
  --report /logs/artifacts/candidate-patch-export.json

echo "oracle: submitted the unmodified baseline recipe of P078_automaton_constrained_control" >&2
