"""Loadability-only gate: is this artifact resolvable at all?

Runs in the frozen score image with the score mounts, before the formal
evaluation spends its budget on an artifact it cannot load. It resolves the
artifact shape, refuses custom code, and writes a small JSON report. It
produces no metric and no reward: a pass here says nothing about quality or
about the judging cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
_rsi_own_dir = str(HERE)
if not sys.path or sys.path[0] != _rsi_own_dir:
    sys.path.insert(0, _rsi_own_dir)
if _rsi_own_dir != "/opt/harness" and "/opt/harness" not in sys.path:
    sys.path.insert(1, "/opt/harness")
if len(HERE.parents) > 2:
    _rsi_repo_support = HERE.parents[2] / "template" / "support"
    if (_rsi_repo_support / "rsi_task_support" / "__init__.py").is_file():
        sys.path.insert(2, str(_rsi_repo_support))

import generate  # noqa: E402
import grade  # noqa: E402
from rsi_task_support import artifacts, receipts  # noqa: E402


def validate(checkpoint: Path, assets_root: Path) -> dict[str, Any]:
    reference = assets_root / "models/start"
    description = artifacts.describe(checkpoint, reference if reference.is_dir() else None)
    custom = artifacts.check_no_custom_code(checkpoint)
    kind = generate.artifact_kind(checkpoint)
    return {
        "task": grade.TASK_ID,
        "status": "loadable_shape",
        "note": "shape and custom-code checks only; no model was loaded, nothing was "
        "generated and no score exists",
        "artifact": description,
        "custom_code": custom,
        "artifact_kind": kind,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default=grade.TASK_ID)
    parser.add_argument("--checkpoint", type=Path, default=Path("/ckpt"))
    parser.add_argument("--assets", type=Path, default=Path("/assets"))
    parser.add_argument("--output", type=Path, default=Path("/out/validation.json"))
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        print(json.dumps({"validate_checkpoint_smoke": "passed", "task": grade.TASK_ID}))
        return
    try:
        report = validate(arguments.checkpoint.resolve(), arguments.assets.resolve())
    except (artifacts.ArtifactViolation, grade.ArtifactGateError, generate.GenerationError) as error:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps({"task": grade.TASK_ID, "status": "failed", "reason": str(error)}, indent=2),
            encoding="utf-8",
        )
        print(f"checkpoint validation failed: {error}", file=sys.stderr)
        raise SystemExit(receipts.EXIT_PRECONDITION) from error
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
