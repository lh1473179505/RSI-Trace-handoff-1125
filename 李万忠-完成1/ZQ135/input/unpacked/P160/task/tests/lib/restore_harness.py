#!/usr/bin/env python3
"""Restore the frozen evaluation harness from the image-baked trusted copy.

Container B runs the candidate's retrain in the same container that later scores,
so the retrain CAN reach /opt/harness. This is DETECTION AND REPAIR, not
isolation, and task.toml says so: every file under the live harness is compared
with the read-only copy taken at image build time -- before any candidate code
existed -- differences are listed, and the trusted bytes are copied back before
any scoring happens.

--require-clean re-checks afterwards and fails if anything still differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index(root: Path) -> dict:
    out = {}
    if not root.is_dir():
        return out
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        out[str(path.relative_to(root))] = digest(path)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--json", default="")
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args()

    trusted, harness = Path(args.trusted), Path(args.harness)
    report = {
        "trusted": str(trusted),
        "harness": str(harness),
        "isolation_claim": "none: detection and repair only; see task.toml [metadata.isolation]",
    }
    if not trusted.is_dir():
        report["status"] = "failed"
        report["reason"] = "no trusted harness copy at " + str(trusted)
    else:
        live = index(harness)
        expected = index(trusted)
        modified = sorted(k for k in expected if live.get(k) != expected[k])
        extra = sorted(k for k in live if k not in expected)
        report["modified_or_missing"] = modified
        report["unexpected_files"] = extra
        if args.require_clean:
            report["status"] = "clean" if not modified and not extra else "failed"
        else:
            for rel in extra:
                try:
                    (harness / rel).unlink()
                except OSError as error:
                    report.setdefault("remove_errors", []).append(rel + ": " + str(error))
            for rel in expected:
                src, dst = trusted / rel, harness / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    try:
                        os.chmod(dst, 0o644)
                    except OSError:
                        pass
                shutil.copy2(src, dst)
                os.chmod(dst, 0o755 if dst.suffix == ".sh" else 0o444)
            for junk in list(harness.rglob("__pycache__")):
                shutil.rmtree(junk, ignore_errors=True)
            residue = index(harness)
            still = sorted(k for k in expected if residue.get(k) != expected[k])
            report["restored"] = True
            report["still_different"] = still
            report["status"] = "restored" if not still else "failed"
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] in ("restored", "clean") else 1


if __name__ == "__main__":
    raise SystemExit(main())
