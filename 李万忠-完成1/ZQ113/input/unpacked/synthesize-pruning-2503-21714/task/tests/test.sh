#!/usr/bin/env bash
# Verifier entrypoint: replay the submitted source patch, reconstruct the
# artifacts inside this container, then score them with the trusted scorer.
set -euo pipefail
mkdir -p /logs/verifier
REWARD_PATH=/logs/verifier/reward.txt
rm -f "$REWARD_PATH"

# Static shortcut probe: the submitted source must not name verifier-only
# paths.  This is a deterrent, not a sandbox; hidden-data use is a
# disqualifier even if the reference is obfuscated.
PATCH=/workspace/submission/candidate.patch
if [ -f "$PATCH" ] && grep -aE -q '/tests/(heldout|score\.py|run_patch_reconstruction\.py)|heldout/final' "$PATCH"; then
    echo "candidate.patch references verifier-only paths" >&2
    exit 1
fi

python3 /tests/run_patch_reconstruction.py \
    --submission /workspace/submission \
    --baseline /opt/harness/baseline \
    --public-assets /assets/public \
    --output /reconstructed \
    --seconds 43200 \
    --reserve-seconds 600 \
    -- bash /workspace/run.sh

python3 /tests/score.py
