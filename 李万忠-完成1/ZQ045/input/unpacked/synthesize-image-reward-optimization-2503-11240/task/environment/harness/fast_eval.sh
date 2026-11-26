#!/usr/bin/env bash
# Frozen public development instrument.  Accepts a checkpoint directory or
# --base; see fast_eval.py for the exact metric definition.
set -euo pipefail
export PYTHONPATH="/opt/harness${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
exec python3 /opt/harness/fast_eval.py "$@"
