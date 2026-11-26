#!/usr/bin/env bash
# Container A -> container B, run by Harbor's [[verifier.collect]] hook after the
# exploration phase ends and before A is destroyed.
#
# It exports the candidate's SOURCE recipe and nothing else. /patch is declared in
# task.toml `artifacts`, so Harbor collects it, sanitises it and restores it at the
# same absolute path inside the separate verifier container.
#
# No weights, no exploration checkpoint and no decoded data can cross: the policy
# in recipe_tool.py refuses them here, and container B re-applies the same policy
# to the archive it receives.
set -uo pipefail

OUT_DIR=${RECIPE_OUT_DIR:-/patch}
mkdir -p "${OUT_DIR}"

python3 /opt/harbor/recipe_tool.py export \
  --workspace /workspace \
  --baseline /opt/baseline \
  --out "${OUT_DIR}"
rc=$?

# A refusal is reported, not hidden, and it is not fatal to the collect hook:
# container B treats a missing or refused recipe as "no submission", which is 0.
if [ "$rc" -ne 0 ]; then
  echo "[collect] the workspace is not an acceptable source recipe; see ${OUT_DIR}/candidate_manifest.json" >&2
fi
ls -l "${OUT_DIR}" >&2 || true
exit 0
