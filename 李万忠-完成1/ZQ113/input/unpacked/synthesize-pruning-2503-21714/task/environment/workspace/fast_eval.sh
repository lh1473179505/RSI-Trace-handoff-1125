#!/usr/bin/env bash
# Public fast development evaluation on the visible development split.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ART="${1:?usage: fast_eval.sh <artifact-directory>}"
shift
python3 "$HERE/dev_eval.py" --artifact "$ART" "$@"
