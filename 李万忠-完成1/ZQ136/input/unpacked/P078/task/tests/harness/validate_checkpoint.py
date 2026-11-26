"""Loadability only: can the published artifact be driven at all?

Same image and mounts as the scoring phase, no tier, no number. It resolves the
artifact, applies the structural gate and drives it for a few hundred steps on
a fixture configuration. A pass says the submission is runnable; it says
nothing about its score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# --- path prelude (exact-depth safe) --------------------------------------- #
# _rsi_own_dir is the file's own directory and is placed at the front of
# sys.path below, so a sibling module is never shadowed by an unrelated
# /opt/harness on a development host.
_rsi_own_dir = str(HERE)
_CANDIDATES = [_rsi_own_dir, "/opt/harness"]
if len(HERE.parents) > 2:
    _CANDIDATES.append(str(HERE.parents[2] / "template" / "support"))
# reversed(), so that after the inserts the file's own directory is FIRST and an
# unrelated /opt/harness on a development host cannot shadow a sibling module.
for _candidate in reversed(_CANDIDATES):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)
# --- end path prelude ------------------------------------------------------ #

import submission_check  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("/ckpt"))
    arguments = parser.parse_args()
    try:
        report = submission_check.check_artifact(arguments.checkpoint.resolve())
    except submission_check.SubmissionError as error:
        print(json.dumps({"status": "failed", "reason": str(error)}), file=sys.stderr)
        return 1
    print(json.dumps({"status": "loadable", **report}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
