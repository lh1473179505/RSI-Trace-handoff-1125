#!/usr/bin/env python3
"""Fail closed, with a readable diagnosis, when an external asset is absent.

THE ASSETS OF THIS TASK ARE NOT IN THE IMAGE. They are read-only mounts that
the platform provisions at the paths below; task.toml ``[metadata.assets]``
records what each one is (upstream id, revision or derivation, and the
identity check the harness applies once the bytes are there). Nothing here
downloads anything, and nothing here substitutes a placeholder: an absent
mount is reported and the phase stops.

This check is a PRESENCE and SHAPE check only. The identity check -- file
count, size and digest against the pinned manifest -- is the harness's own
(``rsi_task_support.assets``) and runs inside the evaluators, which refuse to
produce a score if it fails.

Generated for P078_automaton_constrained_control. stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TASK_ID = "P078_automaton_constrained_control"
EXPLORE_BUDGET_SEC = 14400
REQUIRED = {
    "explore": [
        {
            "alias": "data/dev",
            "identity": "kind=derived_dataset; upstream=generated_by_this_task@automaton-constrained-v1; membership_digest=0d41b5cd2cccb100b6cf749a2d279d3ccb7b9844c28d5579ae21f7246260b03f; mount=/assets/data/dev; phases=['explore']; provisioning=external_deferred_not_in_image",
            "path": "/assets/data/dev"
        },
        {
            "alias": "data/train",
            "identity": "kind=derived_dataset; upstream=generated_by_this_task@automaton-constrained-v1; membership_digest=1058a76a25676091403c522be2c3f18e4ce6ba3303e6edd022dc002e171fa75d; mount=/assets/data/train; phases=['explore', 'retrain']; provisioning=external_deferred_not_in_image",
            "path": "/assets/data/train"
        }
    ],
    "formal": [
        {
            "alias": "data/final",
            "identity": "kind=derived_dataset; upstream=generated_by_this_task@automaton-constrained-v1; membership_digest=17880e115956548e130890fd21e9959322e308568441ffd4a04d39e65c2c937b; mount=/assets/data/final; phases=['score']; provisioning=external_deferred_not_in_image",
            "path": "/assets/data/final"
        },
        {
            "alias": "data/train",
            "identity": "kind=derived_dataset; upstream=generated_by_this_task@automaton-constrained-v1; membership_digest=1058a76a25676091403c522be2c3f18e4ce6ba3303e6edd022dc002e171fa75d; mount=/assets/data/train; phases=['explore', 'retrain']; provisioning=external_deferred_not_in_image",
            "path": "/assets/data/train"
        }
    ]
}


def _probe(entry: dict) -> dict:
    path = Path(entry["path"])
    state = "missing"
    detail = ""
    if path.is_dir():
        children = [child for child in path.iterdir()]
        state = "present" if children else "empty_directory"
        detail = f"{len(children)} entries"
    elif path.is_file():
        size = path.stat().st_size
        state = "present" if size > 0 else "empty_file"
        detail = f"{size} bytes"
    return dict(entry, state=state, detail=detail)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=sorted(REQUIRED), required=True)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument(
        "--write-deadline",
        type=Path,
        default=None,
        help="write an absolute phase deadline for /opt/harness/timer.sh",
    )
    parser.add_argument(
        "--budget-sec",
        type=int,
        default=EXPLORE_BUDGET_SEC,
        help="phase budget used for the deadline file",
    )
    args = parser.parse_args()

    if args.write_deadline is not None:
        try:
            if not args.write_deadline.exists():
                args.write_deadline.parent.mkdir(parents=True, exist_ok=True)
                args.write_deadline.write_text(
                    json.dumps(
                        {
                            "task_id": TASK_ID,
                            "phase": args.phase,
                            "budget_sec": args.budget_sec,
                            "deadline_unix": int(time.time()) + int(args.budget_sec),
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        except OSError as error:
            print(f"asset_check: could not write the deadline file: {error}", file=sys.stderr)

    rows = [_probe(entry) for entry in REQUIRED[args.phase]]
    bad = [row for row in rows if row["state"] != "present"]
    report = {
        "record_type": "external_asset_presence",
        "task_id": TASK_ID,
        "phase": args.phase,
        "checked": rows,
        "missing": [row["path"] for row in bad],
        "ok": not bad,
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    for row in rows:
        print(f"[{row['state']:>16}] {row['path']}  ({row['alias']}: {row['identity']})")
    if bad:
        print(
            "\nasset_check: the external assets above are not mounted. They are provisioned "
            "by the platform, not by this image, and nothing in this task downloads or "
            "fabricates them. See [metadata.assets] in task.toml for what each path must "
            f"hold. Phase {args.phase!r} of {TASK_ID} cannot run.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
