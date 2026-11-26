"""Build-time self-check. Fails the build instead of shipping a broken image.

What each part catches:

1. **the base survived the family install** -- an unpinned resolve can replace
   the base image's torch; this task never imports it, but a replaced base
   means the image is not the one the digest claims;
2. **`pip check` is clean**, judged by exit status rather than by empty stdout;
3. **this task's own code imports with the standard library only** -- the whole
   measuring path is imported with the site packages hidden, so a dependency
   that crept in silently fails the build rather than the first evaluation;
4. **the documented layout exists** -- every path named in instruction.md is a
   promise;
5. **the protocol identity holds inside the image** -- the fingerprint over the
   baked measuring files must equal the one pinned in grader_identity.py;
6. **the harness and trainer self-checks pass inside the image**, on fixtures.

STATUS: this file has never run. No image has been built for this task; see
task.toml's image_status and the Dockerfile header for why.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

EXPECTED = {"torch": "2.8.0"}
LAYOUT = (
    "/workspace/run.sh",
    "/workspace/train.py",
    "/workspace/agent_template.py",
    "/opt/harness/grade.py",
    "/opt/harness/envsuite.py",
    "/opt/harness/runner.py",
    "/opt/harness/agent_worker.py",
    "/opt/harness/grader_identity.py",
    "/opt/harness/derived_pins.json",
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
    ["python3", "/opt/harness/envsuite.py"],
    ["python3", "/opt/harness/runner.py"],
    ["python3", "/opt/harness/grade.py", "--smoke"],
    ["python3", "/opt/harness/fast_eval.py", "--smoke"],
    ["python3", "/opt/harness/final_eval.py", "--smoke"],
    ["python3", "/opt/harness/submission_check.py", "--smoke"],
    ["python3", "/workspace/train.py", "--self-check"],
)
# Imported with -S (no site packages) to prove the standard library is enough.
STDLIB_ONLY = ("envsuite", "runner", "grade", "agent_worker")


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
        try:
            module = importlib.import_module(name)
        except ImportError as error:
            fail(f"{name} does not import: {error}")
        actual = getattr(module, "__version__", "")
        if not str(actual).startswith(expected):
            fail(f"expected {name} {expected}, got {actual}")

    for path in LAYOUT:
        if not Path(path).exists():
            fail(f"the documented layout is missing {path}")

    stdlib = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys; sys.path.insert(0, '/opt/harness'); "
            + "; ".join(f"import {name}" for name in STDLIB_ONLY)
            + "; print('ok')",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if stdlib.returncode != 0:
        fail(
            "the measuring code no longer imports with the standard library alone:\n"
            + stdlib.stdout
            + stdlib.stderr
        )

    sys.path.insert(0, "/opt/harness")
    import grader_identity  # noqa: PLC0415

    try:
        grader_identity.require(Path("/opt"))
    except grader_identity.GraderIdentityError as error:
        fail(f"the baked measuring files are not the pinned ones: {error}")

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
