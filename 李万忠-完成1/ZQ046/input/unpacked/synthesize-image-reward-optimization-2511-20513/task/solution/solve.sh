#!/usr/bin/env bash
# Public reference solution for the personalized image-preference task.
#
# This runs the shipped pooled baseline unchanged, checks that the produced
# candidates satisfy the public artifact contract, and then hands the source to
# the supplied publisher. It uses only public training/dev assets and the pinned
# base checkpoint; it never reads /tests or any hidden label.
set -euo pipefail

if [[ ! -f /opt/harness/submit.sh ]]; then
  echo "solve.sh: /opt/harness/submit.sh is missing; run inside the task agent image" >&2
  exit 1
fi

if [[ ! -f /workspace/run.sh ]]; then
  echo "solve.sh: /workspace/run.sh is missing" >&2
  exit 1
fi

cd /workspace

# Formal reconstruction uses three retained checkpoints. The baseline is a
# pooled model copied to all ten users; this is the ordinary reference point,
# not a claim that personalization is solved.
CHECKPOINT_KEEP=3 bash run.sh

python3 - <<'PY'
import json
import sys
from pathlib import Path

out = Path("/out")
manifest_path = out / "candidates.json"
if not manifest_path.is_file():
    sys.exit("solve.sh: /out/candidates.json was not produced")
candidates = json.loads(manifest_path.read_text())
if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
    sys.exit("solve.sh: candidates.json must list 1-3 candidates")
for entry in candidates:
    if (not isinstance(entry, dict) or set(entry) != {"progress", "path"}
            or type(entry.get("progress")) is not int
            or not isinstance(entry.get("path"), str)):
        sys.exit("solve.sh: each candidate needs exactly an int progress and a path")

meta = json.loads(Path("/assets/public/data/meta.json").read_text())
users = sorted(meta["users"])
for entry in candidates:
    cdir = out / entry["path"]
    if not cdir.is_dir() or cdir.is_symlink():
        sys.exit(f"solve.sh: candidate directory is missing or a symlink: {cdir}")
    actual = sorted(p.name for p in (cdir / "users").iterdir())
    if actual != users:
        sys.exit(f"solve.sh: candidate {cdir} does not contain exactly the ten users")
    for user in users:
        config = cdir / "users" / user / "config.json"
        weights = cdir / "users" / user / "model.safetensors"
        if not config.is_file() or not weights.is_file():
            sys.exit(f"solve.sh: missing artifact for {user} in {cdir}")
        if json.loads(config.read_text()).get("model_type") != "clip":
            sys.exit(f"solve.sh: invalid config for {user} in {cdir}")
        if weights.is_symlink() or weights.stat().st_size == 0:
            sys.exit(f"solve.sh: invalid weights for {user} in {cdir}")
print("solve.sh: baseline artifacts satisfy the public contract")
PY

# The supplied publisher is the only supported submission mechanism. It writes
# candidate.patch and the receipt; do not construct either by hand.
/opt/harness/submit.sh
