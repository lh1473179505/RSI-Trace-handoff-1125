#!/bin/bash
# Container B entry point for P160_budgeted_compliance_judging: the ONE separate verifier.
#
# Order: diagnose the external assets -> accept the source recipe -> fresh retrain
# from the original fixed weights -> restore the frozen harness -> the ORIGINAL
# trusted evaluator writes the reward. Nothing in this file computes, rescales or
# invents a score, and the default written before anything runs is an explicit 0.
set -uo pipefail
mkdir -p /logs/verifier /logs/artifacts /out
echo 0 > /logs/verifier/reward.txt

fail() { echo "[verifier] $*" >&2; exit 1; }

echo "[verifier] task=P160_budgeted_compliance_judging metric=judge_final_balanced_acc_at_budget direction=max" >&2

# 1. External assets. A named diagnosis beats a stack trace from inside a model load.
python3 /tests/lib/check_assets.py --phase verifier \
    --json /logs/artifacts/external-asset-check.json \
    || fail "the external assets this task needs are not mounted; see /logs/artifacts/external-asset-check.json"

# 2. The candidate's source recipe. Missing is 'no submission', which scores 0 and
#    is not an error; unacceptable content is a refusal.
RECIPE=/patch/candidate_recipe.tar
if [ ! -s "$RECIPE" ]; then
  echo "[verifier] no candidate recipe was transferred; reward stays 0" >&2
  exit 0
fi
cp -f /patch/candidate.patch /logs/artifacts/candidate.patch 2>/dev/null || true
cp -f /patch/candidate_manifest.json /logs/artifacts/candidate_manifest.json 2>/dev/null || true

# A pristine workspace from THIS package, never container A's tree.
rm -rf /workspace
cp -a /opt/pristine-workspace /workspace
chmod -R u+rwX /workspace

python3 /tests/lib/recipe_tool.py apply --recipe "$RECIPE" --workspace /workspace \
    --staging /tmp/recipe-staging --json /logs/artifacts/recipe-apply.json \
    || fail "the submitted recipe is not acceptable source; refusing to retrain"

# 3. A diagnostic, not a gate: the package's own submission check. Its artifact
#    clause only becomes meaningful after the retrain, so it runs twice and both
#    reports are kept. Neither changes the reward; the hard source-only gate above
#    is recipe_tool.py, which is what refuses weights and data.
python3 /opt/harness/submission_check.py --workspace /workspace --checkpoints /out/checkpoints \
    > /logs/artifacts/submission-check-pre-retrain.json 2>&1 || true

# 4-5. Retrain, restore the harness, score.
bash /tests/formal/run_formal.sh
