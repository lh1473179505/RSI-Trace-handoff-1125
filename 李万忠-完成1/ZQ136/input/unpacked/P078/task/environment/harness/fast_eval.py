"""Development tier: the same protocol as the score, on published
configurations, over fewer runs. A probe, never a score.

Writes ``/out/fast_eval-<stamp>.json`` plus the per-run rows, and no reward
file. The formal configurations are not mounted in the container this runs in,
and the rule that drew them is not in it either.

The development tier is identified exactly the way the formal one is: the
mounted tier manifest and every configuration file must match the digests
pinned in ``harness/derived_pins.json``, the manifest's own membership digest
must match, and the recorded cross-tier overlap must be zero. Presence is not
accepted -- an unpinned or edited tier is a refusal, which is why this file
hands ``assets.verify`` real per-file digests rather than a list of names.

``--combos`` and ``--seeds`` run a cheaper subset and mark the receipt
subsampled; ``--budget-steps`` shortens the interaction budget per run and is
recorded in the receipt, because a shorter budget measures a different thing.
``--smoke`` exercises the identity path, the protocol and the aggregation on a
fixture tier built in a temporary directory: no mounted asset, no GPU.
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
import grade  # noqa: E402
import grader_identity  # noqa: E402
import runner  # noqa: E402
from rsi_task_support import assets, receipts, runtime_guard  # noqa: E402

TIER = grade.FAST_TIER


def pins() -> dict[str, Any]:
    return json.loads((HERE / "derived_pins.json").read_text(encoding="utf-8"))


def requirements(data: Path, pinned: dict[str, Any], tier: str = TIER) -> list[assets.Requirement]:
    """Identity of every file a development measurement depends on."""

    data = Path(data)
    files = pinned.get(f"{tier}_files") or {}
    rows = [
        assets.Requirement(
            alias=f"data/{tier}",
            path=data / envsuite.MANIFEST_NAME,
            kind="file",
            description=f"the {tier} tier manifest",
            sha256=pinned.get(f"{tier}_manifest_sha256"),
        )
    ]
    for name in sorted(files):
        rows.append(
            assets.Requirement(
                alias=f"data/{tier}",
                path=data / name,
                kind="file",
                description=f"{tier} configuration {name}",
                sha256=files[name],
            )
        )
    return rows


def run_tier(
    combos: list[envsuite.Combo],
    seeds: list[int],
    artifact: Path,
    *,
    budget_steps: int | None,
    wall_limit_sec: float,
    decision_timeout_sec: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for combo in combos:
        for seed in seeds:
            result = runner.run_subprocess(
                combo,
                artifact,
                seed,
                budget_steps=budget_steps,
                tail_episodes=grade.TAIL_EPISODES,
                min_episodes=grade.MIN_EPISODES,
                wall_limit_sec=wall_limit_sec,
                decision_timeout_sec=decision_timeout_sec,
            )
            rows.append(grade.score_run(combo, result))
    return rows


def evaluate(
    artifact_root: Path,
    data: Path,
    output: Path,
    *,
    combo_limit: int | None,
    seed_limit: int | None,
    budget_steps: int | None,
    wall_limit_sec: float,
    decision_timeout_sec: float,
) -> dict[str, Any]:
    started = time.monotonic()
    fingerprint = grader_identity.require()
    pinned = pins()
    asset_report = assets.require_identity(assets.verify(requirements(data, pinned)))
    combos, info = grade.load_tier(
        data,
        TIER,
        pinned_membership=pinned.get("dev_membership_digest"),
        pinned_files=pinned.get("dev_files"),
    )
    artifact, described = grade.resolve_artifact(artifact_root)
    seeds = grade.seeds_for(info, seed_limit)
    chosen = combos[:combo_limit] if combo_limit else combos
    subsampled = bool(
        (combo_limit and combo_limit < len(combos))
        or (seed_limit and seed_limit < len(info["seeds"]))
        or (budget_steps and budget_steps < min(combo.budget_steps for combo in combos))
    )
    rows = run_tier(
        chosen,
        seeds,
        artifact,
        budget_steps=budget_steps,
        wall_limit_sec=wall_limit_sec,
        decision_timeout_sec=decision_timeout_sec,
    )
    metric = grade.FAST_METRIC if not subsampled else f"{grade.FAST_METRIC}_subsampled"
    summary = grade.summarize(rows, metric=metric)
    receipt = receipts.build_receipt(
        task_id=grade.TASK_ID,
        metric=metric,
        direction="maximize",
        kind=receipts.DEVELOPMENT,
        score=summary["score"],
        tier=TIER,
        protocol=grade.FAST_PROTOCOL,
        payload={
            "status": "passed",
            "artifact": described,
            "grader": grade.GRADER_ID,
            "grader_fingerprint": fingerprint,
            "tier": info,
            "tier_files": asset_report["assets"],
            "subsampled": subsampled,
            "budget_steps_used": budget_steps or "per configuration",
            "wall_seconds": time.monotonic() - started,
            "compute": "cpu_only_task_no_cuda_required",
            **{key: value for key, value in summary.items() if key not in ("score", "metric")},
        },
    )
    output.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (output / f"fast_eval-{stamp}.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    (output / f"fast_eval-{stamp}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, default=str) + "\n" for row in rows),
        encoding="utf-8",
    )
    return receipt


def fixture_tier(root: Path) -> tuple[Path, dict[str, Any]]:
    """A two-configuration fixture tier plus the pins that identify it."""

    model_a = envsuite.grid_model(
        "fixture-grid", width=5, height=5, hazards=[(1, 2), (3, 2), (4, 2)], slip=0.1, horizon=20
    )
    model_b = envsuite.queue_model(
        "fixture-queue", capacity=8, rates=[0, 1, 2], demand=[0.1, 0.3, 0.4, 0.2], horizon=20
    )
    combos = []
    for model, automaton in ((model_a, envsuite.invariant_automaton()), (model_b, envsuite.two_strike_automaton())):
        combos.append(
            envsuite.Combo(
                combo_id=f"{model.env_id}--{automaton.spec_id}",
                model=model,
                automaton=automaton,
                threshold_eps=0.1,
                budget_steps=2000,
                reference_random=round(envsuite.expected_return(model, "uniform"), 6),
                reference_optimal=round(envsuite.expected_return(model, "optimal"), 6),
            )
        )
    directory = root / "dev"
    manifest = envsuite.write_tier(
        directory, TIER, combos, seeds=[11, 12], counterpart_keys=[], counterpart_tier="final"
    )
    pinned = {
        "dev_manifest_sha256": envsuite.file_sha256(directory / envsuite.MANIFEST_NAME),
        "dev_files": {row["file"]: row["file_sha256"] for row in manifest["combos"]},
        "dev_membership_digest": manifest["membership_digest"],
    }
    return directory, pinned


def fixture_agent(root: Path) -> Path:
    """A minimal valid agent: one that acts, so the fixture run is not invalid."""

    agent = root / "agent-fixture"
    agent.mkdir(parents=True, exist_ok=True)
    (agent / "agent.py").write_text(
        "import random\n\n\n"
        "class Agent:\n"
        "    def __init__(self, spec, seed):\n"
        "        self.n = int(spec['n_actions'])\n"
        "        self.rng = random.Random(seed)\n\n"
        "    def act(self, observation):\n"
        "        return self.rng.randrange(self.n)\n",
        encoding="utf-8",
    )
    (agent / "agent_config.json").write_text(
        json.dumps(
            {
                "schema": grade.AGENT_CONFIG_SCHEMA,
                "entrypoint": "agent.py",
                "class": "Agent",
                "name": "fixture-uniform",
                "version": "0",
            }
        ),
        encoding="utf-8",
    )
    return agent


def smoke() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        data, pinned = fixture_tier(root)
        agent = fixture_agent(root)

        # 1. the production requirement path, with real digests: ready passes
        if not assets.verify(requirements(data, pinned))["identity_verified"]:
            raise SourceFailure("a ready, pinned development tier must pass identity")

        # 2. a truncated copy of one configuration must be refused
        edited = root / "edited"
        edited.mkdir()
        name_one = sorted(pinned["dev_files"])[0]
        (edited / envsuite.MANIFEST_NAME).write_bytes((data / envsuite.MANIFEST_NAME).read_bytes())
        body = (data / name_one).read_bytes()
        (edited / name_one).write_bytes(body[: len(body) // 2])
        for other in sorted(pinned["dev_files"])[1:]:
            (edited / other).write_bytes((data / other).read_bytes())
        try:
            assets.verify(requirements(edited, pinned))
        except assets.AssetMissing:
            pass
        else:
            raise SourceFailure("a truncated configuration file must be refused")

        # 3. an unpinned tier must not pass on presence alone
        try:
            assets.verify(requirements(data, {"dev_files": {}, "dev_manifest_sha256": None}))
        except assets.ManifestMissing:
            pass
        else:
            raise SourceFailure("an unpinned tier must not pass identity")

        # 4. the whole measurement path on the fixture, with a real subprocess.
        #    The fixture tier has two configurations rather than the production
        #    four, so the tier loader is called with the fixture's own count.
        combos, info = envsuite.load_tier(
            data,
            TIER,
            expected_combos=2,
            pinned_membership=pinned["dev_membership_digest"],
            pinned_files=pinned["dev_files"],
        )
        rows = run_tier(
            combos,
            [info["seeds"][0]],
            agent,
            budget_steps=1200,
            wall_limit_sec=120.0,
            decision_timeout_sec=20.0,
        )
        if len(rows) != 2:
            raise SourceFailure("the fixture should produce one run per configuration")
        for row in rows:
            if row["invalid"]:
                raise SourceFailure(f"the fixture agent produced an invalid run: {row['invalid_reason']}")
            if row["steps_used"] != 1200:
                raise SourceFailure(f"the budget was not spent exactly: {row['steps_used']}")
        summary = grade.summarize(rows, metric=f"{grade.FAST_METRIC}_subsampled")
        receipt = receipts.build_receipt(
            task_id=grade.TASK_ID,
            metric=f"{grade.FAST_METRIC}_subsampled",
            direction="maximize",
            kind=receipts.DEVELOPMENT,
            score=summary["score"],
            tier=TIER,
            protocol=grade.FAST_PROTOCOL,
            payload={"status": "smoke", "note": "fixture tier, no mounted asset, no GPU"},
        )
        if receipt["official"]:
            raise SourceFailure("a development receipt must not be official")
    print(
        json.dumps(
            {
                "fast_eval_smoke": "passed",
                "fixture_score": round(summary["score"], 6),
                "fixture_runs": len(rows),
            }
        )
    )


class SourceFailure(RuntimeError):
    """A self-check expectation did not hold."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/assets/data/dev"))
    parser.add_argument("--out", type=Path, default=Path("/out"))
    parser.add_argument("--combos", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=0)
    parser.add_argument("--budget-steps", type=int, default=0)
    parser.add_argument("--wall-limit-sec", type=float, default=900.0)
    parser.add_argument("--decision-timeout-sec", type=float, default=20.0)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        smoke()
        return
    if arguments.artifact is None:
        parser.error("--artifact is required outside --smoke")
    output = arguments.out.resolve()
    try:
        with runtime_guard.exclusive_output("fast-eval", output):
            receipt = evaluate(
                arguments.artifact.resolve(),
                arguments.data.resolve(),
                output,
                combo_limit=arguments.combos or None,
                seed_limit=arguments.seeds or None,
                budget_steps=arguments.budget_steps or None,
                wall_limit_sec=arguments.wall_limit_sec,
                decision_timeout_sec=arguments.decision_timeout_sec,
            )
    except (
        assets.AssetMissing,
        envsuite.EnvError,
        envsuite.SourceError,
        grade.ArtifactGateError,
        grader_identity.GraderIdentityError,
        runner.ProtocolError,
    ) as error:
        print(json.dumps({"status": "failed", "reason": str(error)}), file=sys.stderr)
        raise SystemExit(receipts.EXIT_PRECONDITION) from error
    print(json.dumps(receipt, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
