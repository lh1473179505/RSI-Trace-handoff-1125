#!/usr/bin/env bash
# Entry point for both exploration and clean reconstruction.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE:/opt/harness:${PYTHONPATH:-}"

MODE="${1:-proxy}"
case "$MODE" in
  --formal|formal)
    PROFILE=formal
    export CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-3}"
    if [[ "$CHECKPOINT_KEEP" != "3" ]]; then
      echo "formal reconstruction requires CHECKPOINT_KEEP=3" >&2
      exit 2
    fi
    ;;
  --proxy|proxy)
    PROFILE=proxy
    export CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-2}"
    if [[ "$CHECKPOINT_KEEP" != "1" && "$CHECKPOINT_KEEP" != "2" ]]; then
      echo "exploration trials must retain one or two checkpoints" >&2
      exit 2
    fi
    ;;
  *)
    echo "usage: run.sh [proxy|formal]" >&2
    exit 2
    ;;
esac

exec python3 "$HERE/baseline.py" --profile "$PROFILE"
