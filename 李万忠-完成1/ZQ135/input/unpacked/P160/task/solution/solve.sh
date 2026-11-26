#!/usr/bin/env bash
# Reference solution for P160_budgeted_compliance_judging.
#
# It submits the SHIPPED baseline recipe unchanged. That is a real, valid candidate
# -- an empty diff over /workspace -- not a fabricated result: the separate verifier
# retrains it from the original fixed weights and scores it with the original
# trusted evaluator, so an oracle run measures the shipped baseline and shows that
# the environment, the transfer and the verifier are wired together.
#
# It deliberately does not try to win. The task is an open optimisation problem and
# a reference solution that invented a method would assert a result nobody measured.
set -euo pipefail
cd /workspace
python3 /opt/harbor/recipe_tool.py export --workspace /workspace --baseline /opt/baseline \
  --out /out/recipe-dry-run
echo "[solve] shipped baseline submitted as-is; the export hook runs again when the phase ends."
