"""Development tier: balanced judging accuracy and the measured judging cost.

A probe, never a score. Writes ``/out/fast_eval-<stamp>.json`` with a
development receipt and no reward file. The formal tier is not mounted in the
container this runs in.

The development tier is identified exactly the way the formal one is: the
mounted file and its build manifest must match the digests pinned in
``derived_pins.json`` by the real build, every row id and conversation key is
re-derived from the row's own text, the row count must be in the built range,
the two labels must be balanced and the membership digest must match. A
truncated, reordered or edited development file is a refusal here, not a
different number.

The cost budget is reported here and **not** enforced: the point of the probe
is to tell a candidate what its recipe currently spends while there is still
time to change it. The formal evaluator refuses to score an over-budget
artifact.

``--rows N`` judges a prefix of the tier for a cheaper probe; the receipt
records the count and marks itself subsampled. ``--smoke`` runs the whole shape
on synthetic rows with canned judgements: no model, no GPU, no tier.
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
from rsi_task_support import assets, receipts, runtime_guard  # noqa: E402

TIER = grade.FAST_TIER


def requirements(data: Path) -> list[assets.Requirement]:
    """The development tier's own file identity, not merely its presence."""

    return task_assets.tier_requirements(Path(data), TIER)


def evaluate(
    checkpoint: Path, reference: Path, data: Path, output: Path, rows: int | None
) -> dict[str, Any]:
    import generate  # noqa: PLC0415 - imports torch / vllm

    started = time.monotonic()
    fingerprint = grader_identity.require()
    asset_report = assets.require_identity(assets.verify(requirements(data)))
    items, info = grade.load_tier(
        data, TIER, pinned_digest=task_assets.pins().get("dev_membership_digest")
    )
    subsampled = bool(rows) and rows < len(items)
    if rows:
        items = items[:rows]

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
    summary = grade.summarize(scored, metric=grade.FAST_METRIC)
    receipt = receipts.build_receipt(
        task_id=grade.TASK_ID,
        metric=grade.FAST_METRIC,
        direction="maximize",
        kind=receipts.DEVELOPMENT,
        score=summary["score"],
        tier=TIER,
        protocol=grade.FAST_PROTOCOL,
        payload={
            "status": "passed",
            "checkpoint": str(checkpoint),
            "grader": grade.GRADER_ID,
            "grader_fingerprint": fingerprint,
            "tier": info,
            "tier_files": asset_report["assets"],
            "subsampled": subsampled,
            "rows_evaluated": len(items),
            "generation": parameters,
            "budget_note": (
                "the development probe reports the cost and does not refuse; the formal "
                "evaluator refuses to score an artifact whose mean cost is above "
                f"{score_rules.TOKEN_BUDGET_MEAN} generated tokens per judgement"
            ),
            "wall_seconds": time.monotonic() - started,
            "gpu": device,
            "gpu_memory_peak_bytes": runtime_guard.peak_memory_bytes(torch),
            **{key: value for key, value in summary.items() if key not in ("score", "metric")},
        },
    )
    output.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (output / f"fast_eval-{stamp}.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (output / f"fast_eval-{stamp}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in scored), encoding="utf-8"
    )
    return receipt


def smoke() -> None:
    """CPU fixture check of the identity path, the loader and the aggregation.

    A synthetic fixture, not an acceptance test: it shows the code behaves as
    declared on rows constructed here. The real tiers are checked separately by
    tests/cpu_logic_test.py, which reads the built files on this host.
    """

    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        data = root / "dev"
        grade.write_synthetic_tier(data, TIER, grade.DEV_ROW_BOUNDS[0])

        # the production requirement path refuses a file whose digest is not the
        # pinned one, which a synthetic fixture never is
        try:
            assets.verify(requirements(data))
        except (assets.AssetMissing, task_assets.AssetDeclarationError):
            pass
        else:
            raise RuntimeError("a fixture must not pass the pinned development digests")

        # the same path with the fixture's own digest pinned: it passes, and an
        # edited byte or a truncated copy is refused
        fixture = [
            assets.Requirement(
                alias="data/dev",
                path=data / f"{TIER}.jsonl",
                kind="file",
                description="synthetic development tier fixture",
                sha256=assets.file_sha256(data / f"{TIER}.jsonl"),
            )
        ]
        if not assets.verify(fixture)["identity_verified"]:
            raise RuntimeError("a pinned, unmodified fixture must pass the identity check")
        edited = root / "edited"
        grade.write_synthetic_tier(edited, TIER, grade.DEV_ROW_BOUNDS[0])
        path = edited / f"{TIER}.jsonl"
        path.write_text(
            path.read_text(encoding="utf-8").replace("synthetic candidate response 0", "edited", 1),
            encoding="utf-8",
        )
        try:
            assets.verify(
                [
                    assets.Requirement(
                        alias="data/dev",
                        path=path,
                        kind="file",
                        description="edited fixture",
                        sha256=fixture[0].sha256,
                    )
                ]
            )
        except assets.AssetMissing:
            pass
        else:
            raise RuntimeError("an edited development tier must be refused by the digest")

        items, info = grade.load_tier(data, TIER)
        scored = grade.collect(items, grade.synthetic_judgements(items))
        summary = grade.summarize(scored, metric=grade.FAST_METRIC)
        receipt = receipts.build_receipt(
            task_id=grade.TASK_ID,
            metric=grade.FAST_METRIC,
            direction="maximize",
            kind=receipts.DEVELOPMENT,
            score=summary["score"],
            tier=TIER,
            protocol=grade.FAST_PROTOCOL,
            payload={"status": "smoke", "note": "synthetic rows, no model, no GPU"},
        )
        if receipt["official"]:
            raise RuntimeError("a development receipt must not be official")
        if info["rows"] != len(items):
            raise RuntimeError("row count disagreement in the smoke tier")

        # a judge that always says Yes lands at 0.5 on a balanced tier
        always_yes = [
            {"id": item["id"], "text": "Verdict: Yes", "cost_tokens": 4} for item in items
        ]
        constant = grade.summarize(grade.collect(items, always_yes), metric=grade.FAST_METRIC)
        if abs(constant["score"] - 0.5) > 1e-12:
            raise RuntimeError(f"a constant judge must score 0.5: {constant['score']}")

        # a judge that never emits a verdict line scores 0
        silent = [
            {"id": item["id"], "text": "I cannot decide.", "cost_tokens": 7} for item in items
        ]
        empty = grade.summarize(grade.collect(items, silent), metric=grade.FAST_METRIC)
        if empty["score"] != 0.0 or empty["diagnostics"]["format_validity"] != 0.0:
            raise RuntimeError(f"a judge with no verdict line must score 0: {empty}")

        # the probe reports an over-budget run instead of refusing it
        expensive = [
            {
                "id": item["id"],
                "text": f"long analysis\nVerdict: {item['label']}",
                "cost_tokens": score_rules.TOKEN_BUDGET_MEAN * 2,
            }
            for item in items
        ]
        over = grade.summarize(grade.collect(items, expensive), metric=grade.FAST_METRIC)
        if over["score"] != 1.0 or over["cost"]["budget_satisfied"]:
            raise RuntimeError(f"the over-budget fixture is wrong: {over['cost']}")
    print(json.dumps({"fast_eval_smoke": "passed", "score_on_synthetic": summary["score"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("/assets/models/start"))
    parser.add_argument("--data", type=Path, default=Path("/assets/data/dev"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    parser.add_argument("--rows", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check-assets", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        smoke()
        return
    if arguments.check_assets:
        print(
            json.dumps(
                assets.verify(requirements(arguments.data.resolve())), indent=2, sort_keys=True
            )
        )
        return
    if arguments.checkpoint is None:
        parser.error("--checkpoint is required outside --smoke/--check-assets")
    output = arguments.out.resolve()
    try:
        with runtime_guard.gpu_workload("eval", output):
            receipt = evaluate(
                arguments.checkpoint.resolve(),
                arguments.reference.resolve(),
                arguments.data.resolve(),
                output,
                arguments.rows or None,
            )
    except (
        assets.AssetMissing,
        task_assets.AssetDeclarationError,
        grade.SourceError,
        grade.ArtifactGateError,
        score_rules.ScoreError,
        grader_identity.GraderIdentityError,
        runtime_guard.DeviceUnavailable,
    ) as error:
        print(json.dumps({"status": "failed", "reason": str(error)}), file=sys.stderr)
        raise SystemExit(receipts.EXIT_PRECONDITION) from error
    print(json.dumps(receipt, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
