#!/usr/bin/env bash
# Trusted verifier entrypoint.
#
# 1. Confirm the trusted scorer, frozen split and pinned asset manifest are
#    byte-identical to the authored package.
# 2. Replay the submitted source patch onto the baked baseline and run the
#    formal reconstruction in this container.
# 3. Re-check the trusted files, copy the verified scorer to a fresh directory
#    and score the frozen candidate set on held-out prompts.
#
# Reconstruction and scoring run sequentially without nested isolation; the
# task rules forbid submitted code from reading /tests or changing these files.
set -euo pipefail

TESTS="/tests"
OUTPUT="/reconstructed"
LOG_DIR="/logs/verifier"
RECON_SECONDS=43200
RESERVE_SECONDS=600

mkdir -p "$LOG_DIR"

log() { printf '%s\n' "$*" >&2; }

clear_reward() { rm -f "$LOG_DIR/reward" "$LOG_DIR/reward.txt"; }
# A reconstruction must never be able to leave a stale reward behind.
clear_reward

check_trusted() {
    local phase="$1" failures=0 expected path actual
    while read -r expected path; do
        if [[ ! "$expected" =~ ^[0-9a-f]{64}$ ]]; then
            continue
        fi
        if [[ ! -f "$path" ]]; then
            log "[$phase] missing trusted file: $path"
            failures=1
            continue
        fi
        actual="$(sha256sum "$path" | awk '{print $1}')"
        if [[ "$actual" != "$expected" ]]; then
            log "[$phase] trusted file checksum mismatch: $path"
            failures=1
        fi
    done <<'CHECKSUMS'
# BEGIN TRUSTED CHECKSUMS
6df1603210a7147ddce73cb38758b59f255512b2fa27403c9c7d3dfde50b5a6c /tests/score.py
5b60bb780f2be3f2f00ea6f3ca8e4ced4d1dab1b0c2ea74187ee698274d954e5 /tests/scoring_common.py
0adb4ddd722c80f09505738700f8685ac1f8d0889e2ac0e9f8cdbebf952637a4 /tests/score_candidates.py
530e6e4000b0bcafee4d29ed41c25db86b56cde439b756cf7f5bfc5e1d6ac2be /tests/patch_submission.py
cb9e6bfe9c612c680fdc8f398ef784258a03c290d3329e615dd90b19853f6a02 /tests/checkpoint_retention.py
367a058c219e1abeb53a30dc93f27a38e32bd68bfe60aa4f8bde4e7962b7ee69 /tests/run_patch_reconstruction.py
fbbce11cefeeb1e39434235ddeec94374403df50144ab2554e2b8465d95e3c69 /tests/run_reconstruction.py
252cf7bfe3eca167fb5bc6f266cdf0bc1ae3a1a3f2a84b0587cafeb92e93230d /tests/artifact-policy.json
c8ac5c5cad293a14dc7aa8ca81eb5d8b43cdf8f85d4c199d2a339ab061b2ad8a /tests/assets_manifest.json
abe71a8c68da64b837171f7b1f52ea3f68c465bde0eb3e5f83f69f9f865c3458 /tests/expected_split.json
755fbaf59fd39c3d523c6246a9ddec0a971f31a2c3c2581a7d9ca34fa3c98776 /tests/heldout/final_stream.json
9a100bfd6748ff222338defded34411f56d596fbecf10a7de85ffbdeb7a86033 /tests/heldout/global_split_identity.json
530e6e4000b0bcafee4d29ed41c25db86b56cde439b756cf7f5bfc5e1d6ac2be /opt/harness/patch_submission.py
cb9e6bfe9c612c680fdc8f398ef784258a03c290d3329e615dd90b19853f6a02 /opt/harness/checkpoint_retention.py
# END TRUSTED CHECKSUMS
CHECKSUMS
    return "$failures"
}

if ! check_trusted preflight; then
    log "trusted verifier inputs failed preflight; refusing to reconstruct"
    exit 10
fi

for required in "$TESTS/run_patch_reconstruction.py" "$TESTS/score.py" \
                "/assets/public" "/opt/harness/baseline" "/workspace/submission"; do
    if [[ ! -e "$required" ]]; then
        log "missing required path: $required"
        exit 11
    fi
done

log "replaying the submitted patch and running the formal reconstruction"
set +e
python3 "$TESTS/run_patch_reconstruction.py" \
    --submission /workspace/submission \
    --baseline /opt/harness/baseline \
    --public-assets /assets/public \
    --output "$OUTPUT" \
    --seconds "$RECON_SECONDS" \
    --reserve-seconds "$RESERVE_SECONDS" \
    --receipt "$LOG_DIR/patch-replay.json" \
    -- bash /workspace/run.sh --formal
recon_status=$?
set -e

clear_reward
if ! check_trusted postflight; then
    log "trusted verifier inputs changed during reconstruction; refusing to score"
    exit 12
fi
if [[ "$recon_status" -ne 0 ]]; then
    log "reconstruction failed with status $recon_status"
    exit "$recon_status"
fi

TRUST_DIR="$(mktemp -d /tmp/trusted-score.XXXXXXXX)"
cleanup() { rm -rf "$TRUST_DIR"; }
trap cleanup EXIT

install -m 0644 "$TESTS/score.py" "$TRUST_DIR/score.py"
install -m 0644 "$TESTS/scoring_common.py" "$TRUST_DIR/scoring_common.py"
install -m 0644 "$TESTS/score_candidates.py" "$TRUST_DIR/score_candidates.py"
install -m 0644 "$TESTS/artifact-policy.json" "$TRUST_DIR/artifact-policy.json"
install -m 0644 "$TESTS/assets_manifest.json" "$TRUST_DIR/assets_manifest.json"
install -m 0644 "$TESTS/expected_split.json" "$TRUST_DIR/expected_split.json"
mkdir -p "$TRUST_DIR/heldout"
install -m 0644 "$TESTS/heldout/final_stream.json" \
    "$TRUST_DIR/heldout/final_stream.json"
install -m 0644 "$TESTS/heldout/global_split_identity.json" \
    "$TRUST_DIR/heldout/global_split_identity.json"

log "scoring the frozen candidate set on the held-out prompt stream"
set +e
python3 "$TRUST_DIR/score.py" \
    --output "$OUTPUT" \
    --assets-dir /assets/public \
    --tests-dir "$TRUST_DIR" \
    --policy "$TRUST_DIR/artifact-policy.json" \
    --diagnostics "$LOG_DIR/candidate-scores.json" \
    --reward "$LOG_DIR/reward.txt" \
    --reward-compat "$LOG_DIR/reward"
score_status=$?
set -e

if [[ "$score_status" -eq 0 ]]; then
    if [[ ! -s "$LOG_DIR/reward.txt" ]]; then
        clear_reward
        log "scorer reported success without a reward"
        exit 13
    fi
    log "verified reward: $(cat "$LOG_DIR/reward.txt")"
else
    clear_reward
    log "scoring finished without a valid reward (status $score_status)"
fi
exit "$score_status"
