#!/usr/bin/env bash
# Collected by Harbor from the explore container after the agent stops
# ([[verifier.collect]] in task.toml). It writes exactly ONE thing that crosses
# into the formal container: a unified diff of /workspace against the baseline
# baked into this image, under /logs/artifacts, which Harbor re-materialises in
# the verifier environment at the same path.
#
# No weights, no datasets, no caches and no evaluation receipts cross: the
# exporter transfers only text source files with a source suffix, each at most
# 256 KiB, and records every exclusion in the export report beside the patch.
# That is a size and type restriction, not a proof that no information crosses.
#
# This script always exits 0: a failed export must not destroy the trial, it
# must leave an empty patch and a report saying why.
set -uo pipefail

ARTIFACTS=${HARBOR_ARTIFACTS_DIR:-/logs/artifacts}
mkdir -p "${ARTIFACTS}" 2>/dev/null || true

python3 /opt/harbor/patchkit.py export \
  --baseline /opt/harbor/baseline-workspace \
  --workspace /workspace \
  --patch "${ARTIFACTS}/candidate.patch" \
  --report "${ARTIFACTS}/candidate-patch-export.json"
rc=$?

if [ ! -f "${ARTIFACTS}/candidate.patch" ]; then
  : > "${ARTIFACTS}/candidate.patch" 2>/dev/null || true
  echo "export_patch: the exporter failed (rc=${rc}); an empty patch was left behind." >&2
fi
if [ ! -f "${ARTIFACTS}/candidate-patch-export.json" ]; then
  printf '{"record_type":"candidate_patch_export","exporter_rc":%s,"patch_bytes":0}\n' "${rc}" \
    > "${ARTIFACTS}/candidate-patch-export.json" 2>/dev/null || true
fi
exit 0
