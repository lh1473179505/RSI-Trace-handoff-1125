#!/usr/bin/env bash
# Optional convenience for the exploration agent: check the workspace against the
# exact policy that will be applied when the recipe is exported, without waiting
# for the end of the phase. It changes nothing and submits nothing by itself --
# the real export runs automatically when the exploration phase ends.
set -uo pipefail
python3 /opt/harbor/recipe_tool.py export --workspace /workspace --baseline /opt/baseline \
  --out "${1:-/out/recipe-dry-run}"
