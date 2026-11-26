#!/usr/bin/env bash
# Agent final action: capture its source changes automatically, not a hand-written patch.
# Harbor owns container teardown; do not kill PID 1 before artifact collection.
set -euo pipefail
HARNESS_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HARNESS_DIR/patch_submission.py" submit "$@"
