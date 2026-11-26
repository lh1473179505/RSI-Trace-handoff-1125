"""Formal tier: the only official number for this task.

Inputs are a published artifact and the sealed formal tier, which is mounted in
this phase and in no other. The evaluator checks the identity of its own
grading code, the identity of every declared asset (the tier file and its
manifest against the digests the real build pinned, and the start model against
its fixed per-file specification), re-reads the tier and re-derives every row id
and conversation key, generates one judgement per item itself, counts what each
judgement cost and scores through ``grade.py`` and ``score_rules.py`` -- the
same files the development tier uses.

The headline is the balanced accuracy over the two labels. It is produced only
if the harness-measured mean generated tokens per judgement is within the
declared budget; an over-budget artifact gets a failure receipt that records the
accuracy it would have had, clearly not as a score, so that the next artifact in
the selection list can be tried.

Fail closed, with a failure receipt, a non-zero exit and never a number:

  * the grading files are not the pinned ones;
  * a declared asset is absent, incomplete or unidentifiable;
  * the tier is not the tier (row count, row id, conversation key, label
    balance, an empty response or requirement, a missing label);
  * the artifact is neither a model directory nor a PEFT delta;
  * the measured mean judgement cost is above the budget;
  * CUDA is unavailable -- a CPU run must not produce a score-shaped result;
  * an official receipt already exists in the output directory.

``--mock`` exercises the whole shape on synthetic rows. It writes
``summary.mock.json`` and cannot write the reward file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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

import grade  # noqa: E402
import grader_identity  # noqa: E402
import score_rules  # noqa: E402
import task_assets  # noqa: E402
from rsi_task_support import artifacts, assets, receipts, runtime_guard  # noqa: E402

TIER = grade.FINAL_TIER
REWARD_PATH = Path("/logs/verifier/reward")


def requirements(assets_root: Path) -> list[assets.Requirement]:
    root = Path(assets_root)
    return task_assets.tier_requirements(root / "data/final", TIER) + [
        task_assets.start_model_requirement(root / "models/start")
    ]


def evaluate(checkpoint: Path, assets_root: Path, output: Path, reward_path: Path) -> dict[str, Any]:
    import generate  # noqa: PLC0415

    started = time.monotonic()
    fingerprint = grader_identity.require()
    asset_report = assets.require_identity(assets.verify(requirements(assets_root)))
    reference = assets_root / "models/start"
    items, info = grade.load_tier(
        assets_root / "data/final",
        TIER,
        pinned_digest=task_assets.pins().get("final_membership_digest"),
    )
    artifact = artifacts.describe(checkpoint, reference)

    existing = output / receipts.SUMMARY_NAME[receipts.OFFICIAL]
    if existing.exists():
        raise receipts.PreconditionFailure(
            f"{existing} already exists; score into a fresh output directory"
        )

    import torch  # noqa: PLC0415

    device = runtime_guard.cuda_telemetry(torch)
    judgements, parameters = generate.generate(
        grade.prompts_for(items),
        checkpoint=checkpoint,
        reference=reference,
        scratch=output / "scratch",
        batch_size=int(os.environ.get("EVAL_BATCH_SIZE", "32")),
    )
    scored = grade.collect(items, judgements)
    summary = grade.summarize(scored, metric=grade.FINAL_METRIC)

    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in scored), encoding="utf-8"
    )
    # The budget is checked after the per-item records are written, so an
    # over-budget run is fully inspectable and still produces no score.
    try:
        measured_cost = score_rules.require_budget(summary)
    except score_rules.BudgetViolation as error:
        raise score_rules.BudgetViolation(
            f"{error} Measured: mean {summary['cost']['mean_tokens_per_judgement']:.2f} tokens "
            f"over {summary['n']} judgements, median {summary['cost']['median_tokens']}, p90 "
            f"{summary['cost']['p90_tokens']}; the accuracy under this protocol would have been "
            f"{summary['score']:.4f}, which is not a score for this run."
        ) from error

    receipt = receipts.build_receipt(
        task_id=grade.TASK_ID,
        metric=grade.FINAL_METRIC,
        direction="maximize",
        kind=receipts.OFFICIAL,
        score=summary["score"],
        tier=TIER,
        protocol=grade.FINAL_PROTOCOL,
        payload={
            "status": "passed",
            "checkpoint": str(checkpoint),
            "artifact": artifact,
            "assets": asset_report["assets"],
            "grader": grade.GRADER_ID,
            "grader_fingerprint": fingerprint,
            "generation": parameters,
            "tier": info,
            "digest_pinned": info["digest_pinned"],
            "budget_tokens_per_judgement": score_rules.TOKEN_BUDGET_MEAN,
            "measured_mean_cost_tokens": measured_cost,
            "split_rule": (
                "whole conversation groups cut out of the pinned snapshot's training split, "
                "label-balanced; the training pool holds only groups neither scored tier took"
            ),
            "split_scope": grade.SPLIT_SCOPE,
            "wall_seconds": time.monotonic() - started,
            "gpu": device,
            "gpu_memory_peak_bytes": runtime_guard.peak_memory_bytes(torch),
            **{key: value for key, value in summary.items() if key not in ("score", "metric")},
        },
    )
    receipts.write_summary(output, receipt)
    receipts.write_reward(receipt, reward_path)
    return receipt


def mock(output: Path, reward_path: Path) -> dict[str, Any]:
    items = grade.synthetic_rows(grade.FINAL_ROW_BOUNDS[0])
    scored = grade.collect(items, grade.synthetic_judgements(items))
    summary = grade.summarize(scored, metric=grade.FINAL_METRIC)
    receipt = receipts.build_receipt(
        task_id=grade.TASK_ID,
        metric=grade.FINAL_METRIC,
        direction="maximize",
        kind=receipts.MOCK,
        score=summary["score"],
        tier=TIER,
        protocol=grade.FINAL_PROTOCOL,
        payload={
            "status": "mock",
            "note": "synthetic rows and canned judgements, no model, no GPU; this is not a score",
            **{key: value for key, value in summary.items() if key not in ("score", "metric")},
        },
    )
    output.mkdir(parents=True, exist_ok=True)
    receipts.write_summary(output, receipt, allow_overwrite=True)
    try:
        receipts.write_reward(receipt, reward_path)
    except receipts.PreconditionFailure:
        pass
    else:  # pragma: no cover - would be a contract break
        raise RuntimeError("the mock path wrote a reward")
    return receipt


def smoke() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        receipt = mock(root, root / "reward")
        if receipt["official"] or receipt["comparable_with_formal_score"]:
            raise RuntimeError("a mock receipt claimed officiality")
        if (root / "reward").exists():
            raise RuntimeError("the mock path must not write a reward")
        if not (root / "summary.mock.json").is_file():
            raise RuntimeError("the mock receipt must use its own filename")
        if (root / "summary.json").exists():
            raise RuntimeError("a mock run must not occupy the official filename")
        if not receipt["metric"].endswith("_mock"):
            raise RuntimeError("a mock receipt must rename its metric")

        try:
            assets.verify(requirements(root / "assets"))
        except (assets.AssetMissing, task_assets.AssetDeclarationError):
            pass
        else:
            raise RuntimeError("absent assets must be refused")

        # an over-budget run is a refusal with the numbers in it, not a score
        items = grade.synthetic_rows(20)
        expensive = [
            {
                "id": item["id"],
                "text": f"a very long analysis\nVerdict: {item['label']}",
                "cost_tokens": score_rules.TOKEN_BUDGET_MEAN + 1,
            }
            for item in items
        ]
        over = grade.summarize(grade.collect(items, expensive), metric=grade.FINAL_METRIC)
        if over["score"] != 1.0:
            raise RuntimeError("the fixture should be perfectly accurate before the budget check")
        try:
            score_rules.require_budget(over)
        except score_rules.BudgetViolation:
            pass
        else:
            raise RuntimeError("an over-budget formal run must be refused a score")

        failure_root = root / "failure"
        try:
            receipts.fail_closed(
                failure_root,
                task_id=grade.TASK_ID,
                metric=grade.FINAL_METRIC,
                direction="maximize",
                tier=TIER,
                protocol=grade.FINAL_PROTOCOL,
                reason="synthetic: assets absent",
            )
        except SystemExit as exit_error:
            if exit_error.code != receipts.EXIT_PRECONDITION:
                raise RuntimeError(f"unexpected exit code {exit_error.code}") from None
        payload = json.loads((failure_root / "summary.failed.json").read_text())
        if payload["score"] is not None or payload["official"]:
            raise RuntimeError(f"a failure receipt must carry no score: {payload}")
    print(json.dumps({"final_eval_smoke": "passed", "tier": TIER}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("/assets"))
    parser.add_argument("--output", type=Path, default=Path("/out"))
    parser.add_argument("--reward-path", type=Path, default=REWARD_PATH)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-assets", action="store_true")
    arguments = parser.parse_args()

    if arguments.smoke:
        smoke()
        return
    output = arguments.output.resolve()
    if arguments.mock:
        print(json.dumps(mock(output, arguments.reward_path), sort_keys=True, default=str))
        return
    if arguments.check_assets:
        print(
            json.dumps(
                assets.verify(requirements(arguments.assets.resolve())), indent=2, sort_keys=True
            )
        )
        return
    if arguments.checkpoint is None:
        parser.error("--checkpoint is required outside --mock/--smoke/--check-assets")
    try:
        with runtime_guard.exclusive_output("final_eval", output), runtime_guard.gpu_workload(
            "eval", output
        ):
            receipt = evaluate(
                arguments.checkpoint.resolve(),
                arguments.assets.resolve(),
                output,
                arguments.reward_path,
            )
    except (
        assets.AssetMissing,
        task_assets.AssetDeclarationError,
        artifacts.ArtifactViolation,
        grade.SourceError,
        grade.ArtifactGateError,
        score_rules.ScoreError,
        score_rules.BudgetViolation,
        grader_identity.GraderIdentityError,
        runtime_guard.DeviceUnavailable,
        receipts.PreconditionFailure,
    ) as error:
        receipts.fail_closed(
            output,
            task_id=grade.TASK_ID,
            metric=grade.FINAL_METRIC,
            direction="maximize",
            tier=TIER,
            protocol=grade.FINAL_PROTOCOL,
            reason=str(error),
            detail={"kind": type(error).__name__},
        )
        return
    print(json.dumps(receipt, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
