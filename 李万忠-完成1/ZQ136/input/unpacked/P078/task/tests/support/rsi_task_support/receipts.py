"""Writing results, and the one rule that matters: a mock is never a score.

Every evaluator in this batch writes through this module, so there is a single
place where the distinction between the four possible outcomes is enforced:

  ``official``   a real model was loaded on a real GPU and real rows were
                 scored. Writes ``summary.json`` and the verifier reward file.
  ``development`` a real measurement on the development tier. Writes
                 ``fast_eval-*.json``. Never writes a reward.
  ``mock``       synthetic rows, no model, no GPU. Writes
                 ``summary.mock.json``, renames the metric to ``<metric>_mock``,
                 sets ``official: false``, and **refuses to write a reward**.
  ``failed``     an asset, artifact or protocol precondition did not hold.
                 Writes ``summary.failed.json`` with the reason, exits non-zero,
                 and writes no reward.

The reward file is the only thing an outer harness reads as "the score". Mock
and failed paths cannot reach it: ``write_reward`` raises unless the receipt it
is handed is official. This is the mechanism behind the batch rule that a mock
result must never stand in for a formal score.

Exit codes follow the reference tree's convention: 78 is a configuration or
precondition failure (EX_CONFIG), 75 is "a resource is busy, try later"
(EX_TEMPFAIL).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
EXIT_PRECONDITION = 78
EXIT_BUSY = 75

OFFICIAL = "official"
DEVELOPMENT = "development"
MOCK = "mock"
FAILED = "failed"
KINDS = (OFFICIAL, DEVELOPMENT, MOCK, FAILED)

SUMMARY_NAME = {
    OFFICIAL: "summary.json",
    DEVELOPMENT: "summary.development.json",
    MOCK: "summary.mock.json",
    FAILED: "summary.failed.json",
}


class PreconditionFailure(RuntimeError):
    """A precondition for producing a score did not hold. Fail closed."""


def atomic_json(path: Path, value: Any) -> Path:
    """Write JSON through a temporary file, so a reader never sees a half file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return path


def build_receipt(
    *,
    task_id: str,
    metric: str,
    direction: str,
    kind: str,
    score: float | None,
    tier: str,
    protocol: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a receipt whose own fields say what it is worth."""

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if direction not in ("maximize", "minimize"):
        raise ValueError(f"direction must be maximize or minimize, got {direction!r}")
    if kind in (OFFICIAL, DEVELOPMENT) and score is None:
        raise ValueError(f"a {kind} receipt must carry a score")
    reported_metric = f"{metric}_mock" if kind == MOCK else metric
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task_id": task_id,
        "metric": reported_metric,
        "metric_base": metric,
        "direction": direction,
        "tier": tier,
        "result_kind": kind,
        "official": kind == OFFICIAL,
        "comparable_with_formal_score": kind == OFFICIAL,
        "score": score,
        "protocol": protocol,
        "measurement_status": {
            OFFICIAL: "measured_on_gpu_real_rows",
            DEVELOPMENT: "measured_on_gpu_development_rows",
            MOCK: "synthetic_rows_no_model_not_a_score",
            FAILED: "not_measured",
        }[kind],
        "image_digest": os.environ.get("IMAGE_DIGEST"),
        "offline": True,
    }
    if payload:
        overlap = sorted(set(payload) & set(receipt))
        # A payload key that shadows a contract key would let a task redefine
        # "official" locally, which is the one thing this module exists to stop.
        protected = {"official", "result_kind", "comparable_with_formal_score", "metric"}
        clashing = sorted(set(overlap) & protected)
        if clashing:
            raise ValueError(f"payload may not override contract fields {clashing}")
        receipt.update(payload)
    return receipt


def write_summary(output: Path, receipt: dict[str, Any], *, allow_overwrite: bool = False) -> Path:
    """Write the receipt under the name its kind dictates."""

    kind = receipt["result_kind"]
    path = output / SUMMARY_NAME[kind]
    if path.exists() and not allow_overwrite:
        raise PreconditionFailure(
            f"refusing to overwrite an existing receipt: {path}. Score into a fresh "
            "output directory so a second run cannot be mistaken for the first."
        )
    return atomic_json(path, receipt)


def write_reward(receipt: dict[str, Any], reward_path: Path) -> Path:
    """Write the scalar an outer harness reads -- official receipts only."""

    if receipt.get("result_kind") != OFFICIAL or not receipt.get("official"):
        raise PreconditionFailure(
            f"a {receipt.get('result_kind')!r} receipt may not write a reward. Only a "
            "measurement of real rows with a real artifact is a score."
        )
    score = receipt.get("score")
    if not isinstance(score, (int, float)):
        raise PreconditionFailure(f"official receipt has no numeric score: {score!r}")
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.write_text(f"{float(score):.10f}\n", encoding="utf-8")
    return reward_path


def fail_closed(
    output: Path,
    *,
    task_id: str,
    metric: str,
    direction: str,
    tier: str,
    protocol: str,
    reason: str,
    detail: dict[str, Any] | None = None,
    exit_code: int = EXIT_PRECONDITION,
) -> None:
    """Record why no score exists and exit non-zero. Never returns."""

    receipt = build_receipt(
        task_id=task_id,
        metric=metric,
        direction=direction,
        kind=FAILED,
        score=None,
        tier=tier,
        protocol=protocol,
        payload={"status": "failed", "reason": reason, "detail": detail or {}},
    )
    try:
        write_summary(output, receipt, allow_overwrite=True)
    except OSError as error:  # the output mount itself may be the problem
        print(f"could not write a failure receipt: {error}", file=sys.stderr)
    print(f"FAIL CLOSED [{task_id}/{tier}]: {reason}", file=sys.stderr)
    raise SystemExit(exit_code)


def smoke() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        official = build_receipt(
            task_id="t",
            metric="m",
            direction="maximize",
            kind=OFFICIAL,
            score=0.5,
            tier="final",
            protocol="p",
        )
        if official["metric"] != "m" or not official["official"]:
            raise RuntimeError(f"bad official receipt: {official}")
        write_summary(root, official)
        if not (root / "summary.json").is_file():
            raise RuntimeError("summary.json was not written")
        write_reward(official, root / "reward")
        if (root / "reward").read_text().strip() != "0.5000000000":
            raise RuntimeError("reward content wrong")
        try:
            write_summary(root, official)
        except PreconditionFailure:
            pass
        else:
            raise RuntimeError("overwriting a receipt must be refused")

        mock = build_receipt(
            task_id="t",
            metric="m",
            direction="maximize",
            kind=MOCK,
            score=0.9,
            tier="final",
            protocol="p",
        )
        if mock["metric"] != "m_mock" or mock["official"]:
            raise RuntimeError(f"a mock receipt must be marked: {mock}")
        write_summary(root, mock)
        if not (root / "summary.mock.json").is_file():
            raise RuntimeError("the mock receipt must use its own filename")
        try:
            write_reward(mock, root / "reward-mock")
        except PreconditionFailure:
            pass
        else:
            raise RuntimeError("a mock receipt must not be able to write a reward")
        if (root / "reward-mock").exists():
            raise RuntimeError("the mock path wrote a reward file anyway")

        failed = build_receipt(
            task_id="t",
            metric="m",
            direction="maximize",
            kind=FAILED,
            score=None,
            tier="final",
            protocol="p",
        )
        try:
            write_reward(failed, root / "reward-failed")
        except PreconditionFailure:
            pass
        else:
            raise RuntimeError("a failed receipt must not write a reward")

        try:
            build_receipt(
                task_id="t",
                metric="m",
                direction="maximize",
                kind=MOCK,
                score=0.1,
                tier="final",
                protocol="p",
                payload={"official": True},
            )
        except ValueError:
            pass
        else:
            raise RuntimeError("a payload must not be able to claim officiality")

        try:
            build_receipt(
                task_id="t",
                metric="m",
                direction="sideways",
                kind=MOCK,
                score=0.1,
                tier="final",
                protocol="p",
            )
        except ValueError:
            pass
        else:
            raise RuntimeError("an unknown direction must be refused")

        try:
            fail_closed(
                root,
                task_id="t",
                metric="m",
                direction="maximize",
                tier="final",
                protocol="p",
                reason="assets missing",
            )
        except SystemExit as exit_error:
            if exit_error.code != EXIT_PRECONDITION:
                raise RuntimeError(f"unexpected exit code {exit_error.code}") from None
        else:
            raise RuntimeError("fail_closed must exit")
        payload = json.loads((root / "summary.failed.json").read_text())
        if payload["official"] or payload["score"] is not None:
            raise RuntimeError(f"a failure receipt must carry no score: {payload}")
    print("receipts.py smoke passed")


if __name__ == "__main__":
    smoke()
