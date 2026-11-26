#!/usr/bin/env bash
# Harbor verifier: replay the source patch, reconstruct directly, then score.
set -euo pipefail
mkdir -p /logs/verifier
rm -rf /reconstructed
rm -f /logs/verifier/patch-replay.json /logs/verifier/reward.txt

python3 /tests/run_patch_reconstruction.py \
  --submission /workspace/submission \
  --baseline /opt/harness/baseline \
  --public-assets /assets/public \
  --output /reconstructed \
  --seconds 43200 \
  --reserve-seconds 600 \
  --receipt /logs/verifier/patch-replay.json \
  -- env CHECKPOINT_KEEP=3 bash /workspace/run.sh

python3 /tests/score.py \
  --reconstructed /reconstructed \
  --heldout /tests/heldout \
  --public-assets /assets/public \
  --model-dir /assets/public/models/clip-vit-base-patch32 \
  --artifact-policy /tests/artifact-policy.json \
  --out /logs/verifier

REWARD=/logs/verifier/reward.txt
if [[ ! -s "$REWARD" ]]; then
  echo "no valid candidate produced a reward" >&2
  exit 1
fi
cat "$REWARD"
