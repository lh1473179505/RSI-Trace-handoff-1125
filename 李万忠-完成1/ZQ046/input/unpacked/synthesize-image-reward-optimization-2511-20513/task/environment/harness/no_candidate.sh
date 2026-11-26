#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || -z "$1" ]]; then
    echo 'Usage: no_candidate.sh "reason"' >&2
    exit 2
fi
HARNESS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HARNESS_DIR/patch_submission.py" submit --no-candidate "$1"
