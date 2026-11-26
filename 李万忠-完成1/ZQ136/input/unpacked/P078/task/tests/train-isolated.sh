#!/usr/bin/env bash
# Candidate execution boundary; scoring remains in the original root-owned entry.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo 'training boundary requires privileged supervisor' >&2; exit 1; }
command -v setpriv >/dev/null
python3 - <<'PY'
import json,os
from pathlib import Path
cfg=json.load(open('/opt/rsi-image-reuse/training-boundary.json'))
for value in cfg['sealed']:
 p=Path(value)
 if not p.exists():raise SystemExit('Missing declared score-only asset: '+value)
 if p.is_symlink() or p.stat().st_uid!=0:raise SystemExit('Unsafe sealed asset root: '+value)
 p.chmod(0o700 if p.is_dir() else 0o600)
for value in ['/tests','/opt/rsi-trusted','/opt/rsi-image-reuse']:
 p=Path(value)
 if p.exists():p.chmod(0o700)
PY
mkdir -p /out /out/tmp
chown -R 20003:20003 /workspace /out
chmod -R u+rwX /workspace /out
if [ "${1:-}" = --check-only ]; then
  # Pass only path names through argv; no final bytes enter the unprivileged process.
  SEALED=$(python3 -c 'import json;print(json.dumps(json.load(open("/opt/rsi-image-reuse/training-boundary.json"))["sealed"]))')
  exec setpriv --reuid=20003 --regid=20003 --clear-groups --no-new-privs --bounding-set=-all \
    python3 -c 'import os,sys,json; paths=json.loads(sys.argv[1]); assert all(not os.access(p,os.R_OK) for p in paths); assert not os.access("/tests",os.R_OK); assert os.access("/workspace",os.W_OK) and os.access("/out",os.W_OK); print("candidate_sealed_data_access_denied")' "$SEALED"
fi
if [ "${1:-}" = --command ]; then shift; else set -- bash /workspace/run.sh "$@"; fi
exec setpriv --reuid=20003 --regid=20003 --clear-groups --no-new-privs --bounding-set=-all "$@"
