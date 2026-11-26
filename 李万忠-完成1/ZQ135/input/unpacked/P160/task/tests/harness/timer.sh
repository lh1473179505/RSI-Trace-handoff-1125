#!/usr/bin/env bash
# Seconds left in the exploration phase.
#
# The host writes /logs/deadline.json with an absolute timestamp when the
# container starts; /logs is read-only here. The deadline is visible and cannot
# be moved. Check it before starting a full development-tier evaluation.

set -euo pipefail

DEADLINE_FILE=${DEADLINE_FILE:-/logs/deadline.json}

if [[ ! -f "${DEADLINE_FILE}" ]]; then
  echo "timer: no deadline at ${DEADLINE_FILE}" >&2
  exit 1
fi

remaining=$(python3 -c '
import json, sys, time
from pathlib import Path
payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(int(payload["deadline_unix"] - time.time()))
' "${DEADLINE_FILE}")

if [[ "${1:-}" == "--seconds" ]]; then
  echo "${remaining}"
  exit 0
fi

if (( remaining < 0 )); then
  printf 'past deadline by %dm %ds\n' $(( -remaining / 60 )) $(( -remaining % 60 ))
else
  printf '%dh %dm %ds remaining\n' \
    $(( remaining / 3600 )) $(( remaining % 3600 / 60 )) $(( remaining % 60 ))
fi
