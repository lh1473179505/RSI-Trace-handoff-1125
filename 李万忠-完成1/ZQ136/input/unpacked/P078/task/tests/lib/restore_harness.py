#!/usr/bin/env python3
"""Restore the read-only harness from the trusted copy baked at image build.

DETECTION AND REPAIR, NOT ISOLATION. In this packaging the retrain and the
scoring run sequentially inside the same verifier container, as root, so
candidate training code can reach ``/opt/harness`` between the two. Every file
of the trusted copy -- taken in the image before any candidate code exists and
made unwritable there -- is hashed against the live tree and restored when it
differs. A second pass with ``--require-clean`` runs immediately before scoring
and fails the verifier if anything still differs. Files that exist only in the
live tree are reported and removed, because an added module can shadow an
import. This is weaker than the separate scoring container of the original
design and is declared as such in task.toml.

stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in sorted(root.rglob("*")):
        if item.is_symlink() or not item.is_file():
            continue
        if "__pycache__" in item.parts:
            continue
        out[item.relative_to(root).as_posix()] = item
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trusted", type=Path, required=True)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args()

    if not args.trusted.is_dir():
        print(f"restore_harness: no trusted copy at {args.trusted}", file=sys.stderr)
        return 2

    trusted = _files(args.trusted)
    live = _files(args.harness)
    restored: list[str] = []
    removed: list[str] = []

    for rel, source in trusted.items():
        target = args.harness / rel
        differs = (
            rel not in live
            or target.is_symlink()
            or sha256_file(target) != sha256_file(source)
        )
        if differs:
            restored.append(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            shutil.copyfile(source, target)
            target.chmod(source.stat().st_mode & 0o777)

    for rel in live:
        if rel in trusted:
            continue
        removed.append(rel)
        (args.harness / rel).unlink()

    report = {
        "record_type": "harness_integrity",
        "trusted": str(args.trusted),
        "harness": str(args.harness),
        "trusted_file_count": len(trusted),
        "restored": restored,
        "restored_count": len(restored),
        "removed_extra": removed,
        "clean_before_this_pass": not restored and not removed,
        "mode": "require_clean" if args.require_clean else "repair",
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if args.require_clean and (restored or removed):
        print(
            "restore_harness: the harness still differed from the trusted copy on the "
            "verification pass; refusing to score.",
            file=sys.stderr,
        )
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
