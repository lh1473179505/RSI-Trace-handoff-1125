#!/usr/bin/env bash
# Public reference solution: install a stronger, reproducible construction
# recipe into the editable workspace and publish it through the supplied
# source-patch harness.  The verifier replays this patch onto a clean baseline
# and reconstructs the artifact from fixed assets; no exploration output is
# reused.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RECIPE="$HERE/reference/strong_prune.py"
test -f "$RECIPE"

cp "$RECIPE" /workspace/run_prune.py
chmod +x /workspace/run_prune.py

# Static sanity only: the GPU construction itself runs in clean reconstruction.
python3 - <<'PY'
import ast
source = open('/workspace/run_prune.py', 'r', encoding='utf-8').read()
ast.parse(source)
import sys
sys.path.insert(0, '/workspace')
from prunelib import spec
heads, neurons = spec.choose_counts(0.70)
assert 0.699 <= spec.compression(heads, neurons) <= 0.701
print('reference recipe parsed; target units:', heads, neurons)
PY

# Final action: publish candidate.patch + submission.json against the fixed baseline.
/opt/harness/submit.sh
