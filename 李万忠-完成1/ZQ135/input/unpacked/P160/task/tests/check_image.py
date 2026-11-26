"""Build-time self-check. Fails the build instead of shipping a broken image.

What each part catches:

1. **the pinned versions survived the install** -- an unpinned resolve can
   replace the base image's torch, or pull a transformers major whose API the
   pinned peft predates. That must fail here, not hours into a formal retrain;
2. **`pip check` is clean**, judged by exit status rather than by empty stdout;
3. **the documented layout exists** -- every path named in instruction.md is a
   promise, and a promise that breaks four hours in is worse than a build
   failure;
4. **the installed layout imports and bootstraps correctly** -- at
   /opt/harness/<name>.py a harness file has only two parents, so a path
   prelude that indexes a third raises IndexError before any check inside it
   can run. Importing each harness module here is what catches that;
5. **the task's own grading identity holds inside the image** -- the digest over
   the baked grading files must equal the one pinned in grader_identity.py;
6. **the asset identity files are present** -- without derived_pins.json and
   start_model_filespecs.json the evaluators cannot identify a tier or the
   start model, and they would fail closed at run time;
7. **the harness self-checks pass inside the image**, on synthetic rows, under
   the installed dependency set.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# CONVERSION NOTE (Harbor-v2 packaging): the version assertions below were
# realigned with the pins this package actually ships (requirements-family.txt
# + requirements.txt). The source package was frozen before the shared
# dependency family moved some pins forward, so it asserted a version its own
# requirements no longer install -- a stale assertion, not a protocol. torch is
# untouched: it comes from the digest-pinned base image. Changes: [{"module": "transformers", "now": "4.57.6", "package": "transformers", "was": "4.55.4"}]
EXPECTED = {
    "torch": "2.8.0",
    "transformers": "4.57.6",
    "peft": "0.20.0",
    "datasets": "4.8.5",
    "accelerate": "1.14.0",
    "numpy": "1.26.4",
    "vllm": "0.11.0",
}
LAYOUT = (
    "/workspace/run.sh",
    "/workspace/train.py",
    "/opt/harness/grade.py",
    "/opt/harness/score_rules.py",
    "/opt/harness/generate.py",
    "/opt/harness/grader_identity.py",
    "/opt/harness/task_assets.py",
    "/opt/harness/derived_pins.json",
    "/opt/harness/start_model_filespecs.json",
    "/opt/harness/fast_eval.py",
    "/opt/harness/fast_eval.sh",
    "/opt/harness/final_eval.py",
    "/opt/harness/submission_check.py",
    "/opt/harness/validate_checkpoint.py",
    "/opt/harness/timer.sh",
    "/opt/harness/rsi_task_support/assets.py",
    "/assets",
    "/out",
)
SELF_CHECKS = (
    ["python3", "/opt/harness/score_rules.py"],
    ["python3", "/opt/harness/grade.py", "--smoke"],
    ["python3", "/opt/harness/generate.py", "--smoke"],
    ["python3", "/opt/harness/task_assets.py"],
    ["python3", "/opt/harness/fast_eval.py", "--smoke"],
    ["python3", "/opt/harness/final_eval.py", "--smoke"],
    ["python3", "/opt/harness/submission_check.py", "--smoke"],
    ["python3", "/opt/harness/validate_checkpoint.py", "--smoke"],
    ["python3", "/workspace/train.py", "--self-check"],
)
# Imported from a directory that is NOT /opt/harness, so the path prelude of
# each module has to work when the file's own directory is the installed one.
INSTALLED_MODULES = (
    "score_rules",
    "grade",
    "generate",
    "grader_identity",
    "task_assets",
    "fast_eval",
    "final_eval",
    "submission_check",
    "validate_checkpoint",
)


def fail(message: str) -> None:
    raise SystemExit(f"check_image: {message}")


def main() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        fail("pip check reported broken requirements:\n" + result.stdout + result.stderr)

    import importlib

    for name, expected in EXPECTED.items():
        module = importlib.import_module(name)
        actual = getattr(module, "__version__", "")
        if not str(actual).startswith(expected):
            fail(f"expected {name} {expected}, got {actual}")

    # The engine is part of the declared environment rather than an optional
    # extra: a formal score generates one judgement per item on an 800-item
    # tier. Its version is checked above; here we only assert it imports.
    import vllm  # noqa: F401, PLC0415

    for path in LAYOUT:
        if not Path(path).exists():
            fail(f"the documented layout is missing {path}")

    for name in INSTALLED_MODULES:
        probe = subprocess.run(
            [sys.executable, "-c", f"import {name}"], cwd="/", capture_output=True, text=True,
            check=False,
        )
        if probe.returncode != 0:
            fail(
                f"import {name} failed from the installed layout (cwd=/):\n"
                + probe.stdout[-1000:]
                + probe.stderr[-2000:]
            )

    sys.path.insert(0, "/opt/harness")
    import grader_identity  # noqa: PLC0415

    try:
        grader_identity.require(Path("/opt"))
    except grader_identity.GraderIdentityError as error:
        fail(f"the baked grading files are not the pinned ones: {error}")

    for command in SELF_CHECKS:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            fail(
                f"self-check failed: {' '.join(command)}\n"
                + completed.stdout[-2000:]
                + completed.stderr[-2000:]
            )

    print("check_image: all checks passed")


if __name__ == "__main__":
    main()
