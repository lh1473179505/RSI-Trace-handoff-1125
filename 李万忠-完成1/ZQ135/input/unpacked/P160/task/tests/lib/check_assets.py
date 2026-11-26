#!/usr/bin/env python3
"""Diagnose the external assets this container needs, before anything expensive.

The models and tiers this task runs on are EXTERNAL assets that are provisioned
separately and mounted read-only under /assets. They are deliberately not part of
this task package: no weights, no pictures and no rows are shipped here, and
nothing is downloaded at build time or at run time.

This script does not verify identity -- the task's own frozen harness does that,
by manifest and by digest, and refuses to score when it fails. This script exists
so that a missing mount produces one clear sentence naming the alias, the expected
path and the recorded identity, instead of a stack trace from inside a model load.

Identities come from required_assets.json beside this file, which is generated
from the original package's asset lock; "UNKNOWN" there means the upstream source
never published an identity, and it is recorded as UNKNOWN rather than guessed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", default=str(HERE / "required_assets.json"))
    parser.add_argument("--phase", default="verifier")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rows, missing = [], []
    for entry in spec["required"]:
        path = Path(entry["path"])
        present = path.exists()
        count = 0
        if present and path.is_dir():
            count = sum(1 for _ in path.rglob("*"))
        elif present:
            count = 1
        usable = present and count > 0
        rows.append({**entry, "present": present, "entries": count, "usable": usable})
        if not usable:
            missing.append(entry)

    report = {
        "task": spec["task"],
        "phase": args.phase,
        "status": "ready" if not missing else "external_assets_missing",
        "assets": rows,
        "provisioning": spec["provisioning"],
    }
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    for entry in missing:
        print(
            f"[assets] MISSING external asset {entry['alias']!r}: expected a read-only mount at "
            f"{entry['path']} (identity: {entry['identity']}). "
            "It is provisioned outside this task package and nothing here may download it.",
            flush=True,
        )
    return 0 if not missing else 78


if __name__ == "__main__":
    raise SystemExit(main())
