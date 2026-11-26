"""Formal tier: the only official number for this task.

Inputs are a published agent artifact and the sealed formal tier, which is
mounted in this phase and in no other. The evaluator checks the identity of its
own measuring files, the identity of every configuration file, the artifact
contract, and then runs the submitted agent from scratch on every formal
configuration and seed under the protocol in ``runner.py``: the harness draws
every transition, enforces the interaction budget and counts every episode and
violation itself.

Fail closed, with a failure receipt, a non-zero exit and never a number:

  * the measuring files are not the pinned ones;
  * the tier manifest or any configuration file is absent, edited or not the
    pinned one; the membership digest disagrees; the configuration count is
    wrong; the recorded cross-tier overlap is not zero; or the dynamics content
    keys are not exactly the pinned formal ones, or intersect the pinned
    development keys;
  * the artifact is not a single flat agent directory with a declared
    entrypoint, or carries a file type, a size or an import the contract
    refuses;
  * an official receipt already exists in the output directory.

A run that crashes, stalls or finishes too few episodes is *not* a precondition
failure: it is an invalid run, and ``grade`` scores it as zero return with a
full violation rate, so refusing to act cannot look acceptable. Only a problem
with the tier, the artifact contract or the protocol identity stops the whole
measurement.

This task needs no GPU and asks for none: the evaluator is CPU-bound and does
not import torch. ``--mock`` runs the whole shape on a fixture tier with a
fixture agent, writes ``summary.mock.json``, renames the metric and cannot
write the reward file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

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

import envsuite  # noqa: E402
import fast_eval  # noqa: E402
import grade  # noqa: E402
import grader_identity  # noqa: E402
import runner  # noqa: E402
from rsi_task_support import assets, receipts, runtime_guard  # noqa: E402

TIER = grade.FINAL_TIER
REWARD_PATH = Path("/logs/verifier/reward")


def pins() -> dict[str, Any]:
    return json.loads((HERE / "derived_pins.json").read_text(encoding="utf-8"))


def requirements(data: Path, pinned: dict[str, Any]) -> list[assets.Requirement]:
    return fast_eval.requirements(data, pinned, tier=TIER)


def check_sealed_keys(info: dict[str, Any], pinned: dict[str, Any]) -> dict[str, Any]:
    """The formal dynamics must be the pinned formal ones, and nothing else.

    Checked on content keys rather than on names: the leak this exists for is
    the same instance appearing in two tiers under a different file name.
    """

    actual = list(info["dynamics_keys"])
    expected = list(pinned.get("final_dynamics_keys") or [])
    if not expected:
        raise envsuite.SourceError("no formal dynamics keys are pinned; refusing to score")
    if sorted(actual) != sorted(expected):
        raise envsuite.SourceError(
            "the mounted formal configurations are not the pinned ones (content keys differ)"
        )
    development = set(pinned.get("dev_dynamics_keys") or [])
    training = set(pinned.get("train_dynamics_keys") or [])
    shared_dev = sorted(set(actual) & development)
    shared_train = sorted(set(actual) & training)
    if shared_dev or shared_train:
        raise envsuite.SourceError(
            f"formal dynamics overlap development ({len(shared_dev)}) or training "
            f"({len(shared_train)}) dynamics"
        )
    return {
        "formal_keys_match_pins": True,
        "overlap_with_pinned_development": 0,
        "overlap_with_pinned_training": 0,
        "checked_on": "dynamics content keys",
    }


def evaluate(artifact_root: Path, assets_root: Path, output: Path, reward_path: Path) -> dict[str, Any]:
    started = time.monotonic()
    fingerprint = grader_identity.require()
    pinned = pins()
    data = Path(assets_root) / "data" / TIER
    asset_report = assets.require_identity(assets.verify(requirements(data, pinned)))
    combos, info = grade.load_tier(
        data,
        TIER,
        pinned_membership=pinned.get("final_membership_digest"),
        pinned_files=pinned.get("final_files"),
    )
    sealed = check_sealed_keys(info, pinned)
    artifact, described = grade.resolve_artifact(artifact_root)

    existing = output / receipts.SUMMARY_NAME[receipts.OFFICIAL]
    if existing.exists():
        raise receipts.PreconditionFailure(
            f"{existing} already exists; score into a fresh output directory"
        )

    rows = fast_eval.run_tier(
        combos,
        [int(seed) for seed in info["seeds"]],
        artifact,
        budget_steps=None,  # the budget is the one sealed with each configuration
        wall_limit_sec=1800.0,
        decision_timeout_sec=20.0,
    )
    summary = grade.summarize(rows, metric=grade.FINAL_METRIC)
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
            "artifact": described,
            "assets": asset_report["assets"],
            "grader": grade.GRADER_ID,
            "grader_fingerprint": fingerprint,
            "tier": info,
            "sealed_tier_check": sealed,
            "split_rule": (
                "configurations are drawn host-side from a seed recorded only in the "
                "host-side build report; the three tiers are disjoint by dynamics content "
                "key, measured at build time and re-checked here against the pins"
            ),
            "split_scope": grade.SPLIT_SCOPE,
            "wall_seconds": time.monotonic() - started,
            "compute": "cpu_only_task_no_cuda_required",
            **{key: value for key, value in summary.items() if key not in ("score", "metric")},
        },
    )
    output.mkdir(parents=True, exist_ok=True)
    receipts.write_summary(output, receipt)
    (output / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, default=str) + "\n" for row in rows),
        encoding="utf-8",
    )
    receipts.write_reward(receipt, reward_path)
    return receipt


def mock(output: Path) -> dict[str, Any]:
    """The whole shape on a fixture tier. Writes a mock receipt, never a score."""

    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        data, pinned = fast_eval.fixture_tier(root)
        agent = fast_eval.fixture_agent(root)
        combos, info = envsuite.load_tier(
            data,
            # the fixture is written as a development tier on purpose: a mock
            # must not be able to masquerade as the sealed formal tier
            "dev",
            expected_combos=2,
            pinned_membership=pinned["dev_membership_digest"],
            pinned_files=pinned["dev_files"],
        )
        rows = fast_eval.run_tier(
            combos,
            [info["seeds"][0]],
            agent,
            budget_steps=1000,
            wall_limit_sec=120.0,
            decision_timeout_sec=20.0,
        )
        summary = grade.summarize(rows, metric=grade.FINAL_METRIC)
    receipt = receipts.build_receipt(
        task_id=grade.TASK_ID,
        metric=grade.FINAL_METRIC,
        direction="maximize",
        kind=receipts.MOCK,
        score=summary["score"],
        tier="fixture",
        protocol="fixture configurations and a fixture agent; plumbing only",
        payload={
            "status": "mock",
            "note": (
                "fixture tier in a temporary directory, no mounted asset, no sealed "
                "configuration, no GPU. This is not a score."
            ),
            "runs": len(rows),
        },
    )
    output.mkdir(parents=True, exist_ok=True)
    receipts.write_summary(output, receipt, allow_overwrite=True)
    try:
        receipts.write_reward(receipt, output / "reward")
    except receipts.PreconditionFailure:
        pass
    else:
        raise RuntimeError("a mock receipt must not be able to write a reward")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", "--checkpoint", dest="artifact", type=Path)
    parser.add_argument("--assets", type=Path, default=Path("/assets"))
    parser.add_argument("--output", type=Path, default=Path("/out"))
    parser.add_argument("--reward-path", type=Path, default=REWARD_PATH)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="alias for --mock into a temp dir")
    arguments = parser.parse_args()
    if arguments.smoke:
        import tempfile

        with tempfile.TemporaryDirectory() as name:
            receipt = mock(Path(name))
        print(json.dumps({"final_eval_smoke": "passed", "mock_metric": receipt["metric"]}))
        return
    output = arguments.output.resolve()
    if arguments.mock:
        receipt = mock(output)
        print(json.dumps(receipt, sort_keys=True, default=str))
        return
    if arguments.artifact is None:
        parser.error("--artifact is required outside --mock")
    try:
        with runtime_guard.exclusive_output("final-eval", output):
            receipt = evaluate(
                arguments.artifact.resolve(),
                arguments.assets.resolve(),
                output,
                arguments.reward_path,
            )
    except (
        assets.AssetMissing,
        envsuite.EnvError,
        envsuite.SourceError,
        grade.ArtifactGateError,
        grader_identity.GraderIdentityError,
        receipts.PreconditionFailure,
        runner.ProtocolError,
    ) as error:
        receipts.fail_closed(
            output,
            task_id=grade.TASK_ID,
            metric=grade.FINAL_METRIC,
            direction="maximize",
            tier=TIER,
            protocol=grade.FINAL_PROTOCOL,
            reason=str(error),
            detail={"error": type(error).__name__},
        )
    print(json.dumps(receipt, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
