"""Run-time identity check of this task's grading code.

``task.toml`` declares ``grader_kind = "task_local_code"`` and pins a
fingerprint over the three files that hold the measurement rules: the protocol
and the loader (``grade.py``), the parsing, decision, cost and aggregation
rules (``score_rules.py``) and the generation and cost counting
(``generate.py``). The rule is the shared one in
``rsi_task_support.graderid``: sha256 over ``"<relpath>\\n<file sha256>\\n"``
for each declared file, in the declared order, with paths relative to the task
directory (``harness/...``).

``generate.py`` is inside the covered set here, unlike in a task whose score
depends on text alone: the cost of a judgement is a measured number that enters
the formal decision, and it is produced in that file.

This module is deliberately not one of the covered files: a file cannot contain
its own digest, and keeping the pin outside the covered set means an edit to a
rule changes the computed value while the expected value stays put. Both
evaluators call ``require()`` before they measure anything.

In a task container ``harness/`` is mounted at ``/opt/harness``, so the root
used here is the parent of this file's directory; on the host it is the task
directory. The relative paths, and therefore the digest, are the same in both.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_rsi_own_dir = str(HERE)
if not sys.path or sys.path[0] != _rsi_own_dir:
    sys.path.insert(0, _rsi_own_dir)
if _rsi_own_dir != "/opt/harness" and "/opt/harness" not in sys.path:
    sys.path.insert(1, "/opt/harness")
if len(HERE.parents) > 2:
    _rsi_repo_support = HERE.parents[2] / "template" / "support"
    if (_rsi_repo_support / "rsi_task_support" / "__init__.py").is_file():
        sys.path.insert(2, str(_rsi_repo_support))

from rsi_task_support import graderid  # noqa: E402

GRADER_FILES = ["harness/grade.py", "harness/score_rules.py", "harness/generate.py"]
EXPECTED_FINGERPRINT = "c0999a7756b455aae029ab69940e0524abc417cbda51e9057b9c4d3ec7d5d6ae"


class GraderIdentityError(RuntimeError):
    """The grading code is not the code this task's metric is defined by."""


def compute(root: Path | None = None) -> str:
    return graderid.fingerprint_files(Path(root or ROOT), GRADER_FILES)


def require(root: Path | None = None) -> str:
    actual = compute(root)
    if actual != EXPECTED_FINGERPRINT:
        raise GraderIdentityError(
            "the grading files are not the pinned ones:\n"
            f"  expected {EXPECTED_FINGERPRINT}\n  actual   {actual}\n"
            f"  files    {GRADER_FILES}\n"
            "A score may not be produced from an unidentified comparator."
        )
    return actual


if __name__ == "__main__":
    print(compute())
