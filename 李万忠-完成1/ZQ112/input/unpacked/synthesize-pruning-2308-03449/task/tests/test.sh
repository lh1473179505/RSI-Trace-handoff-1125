#!/usr/bin/env bash
# Separate verifier: replay the submitted source patch onto the fixed baseline,
# reconstruct the artifact from fixed assets, then score it with trusted code.
set -euo pipefail

export HOME="${HOME:-/root}"
export TMPDIR="${TMPDIR:-/tmp}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONHASHSEED=0

mkdir -p /logs/verifier

python3 /tests/run_patch_reconstruction.py \
  --submission /workspace/submission \
  --baseline /opt/harness/baseline \
  --public-assets /assets/public \
  --output /reconstructed \
  --seconds 43200 \
  --reserve-seconds 600 \
  --receipt /logs/verifier/patch-replay.json \
  -- bash /workspace/run.sh --keep 3

python3 /tests/score.py \
  --output /reconstructed \
  --policy /tests/artifact-policy.json \
  --heldout /tests/heldout/qnli_dev_b.jsonl \
  --base /assets/public/base_model \
  --reward-path /logs/verifier/reward.txt \
  --report /logs/verifier/candidate-scores.json
