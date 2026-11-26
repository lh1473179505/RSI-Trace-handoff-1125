"""Run-time identity check of this task's measuring code.

``task.toml`` declares ``grader_kind = "task_local_code"`` and pins a
fingerprint over the four files that hold the measurement: sha256 over
``"<relpath>\\n<file sha256>\\n"`` per file, in the declared order, with paths
relative to the task directory (``harness/...``). The shared implementation is
``rsi_task_support.graderid``.

Covered: the environment and automaton semantics (``envsuite.py``), the
interaction boundary that draws and counts every transition (``runner.py``),
the child-process protocol (``agent_worker.py``) and the metric itself
(``grade.py``). This module is outside the covered set, because a file cannot
carry its own digest. Both evaluators call ``require()`` before they read a
tier or start an agent.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# --- path prelude (exact-depth safe) --------------------------------------- #
# /opt/harness has exactly two ancestors, so parents[2] must not be indexed
# unconditionally; the repository checkout needs it.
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

from rsi_task_support import graderid  # noqa: E402

GRADER_FILES = [
    "harness/grade.py",
    "harness/envsuite.py",
    "harness/runner.py",
    "harness/agent_worker.py",
]
EXPECTED_FINGERPRINT = "cbd14c0a366a5f050b932200b8cae66fb1d0e9871661889f5fddbeebad5d8e1d"


class GraderIdentityError(RuntimeError):
    """The measuring code is not the code this task's metric is defined by."""


def compute(root: Path | None = None) -> str:
    return graderid.fingerprint_files(Path(root or ROOT), GRADER_FILES)


def require(root: Path | None = None) -> str:
    actual = compute(root)
    if actual != EXPECTED_FINGERPRINT:
        raise GraderIdentityError(
            "the measuring files are not the pinned ones:\n"
            f"  expected {EXPECTED_FINGERPRINT}\n  actual   {actual}\n"
            f"  files    {GRADER_FILES}\n"
            "A number may not be produced from an unidentified protocol."
        )
    return actual


if __name__ == "__main__":
    print(compute())
