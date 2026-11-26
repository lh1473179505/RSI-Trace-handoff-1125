"""Metric definitions, the artifact gate and the scored aggregation.

This file, ``envsuite.py``, ``runner.py`` and ``agent_worker.py`` are the four
files the grader fingerprint covers: together they are the measurement. Nothing
here loads a model, trains, or reaches the network.

The two reported quantities, and why there are two
--------------------------------------------------
A run is one budgeted learning episode-stream on one configuration, from an
untrained start, with the agent's own online updates. Two things are measured
on it, both by ``runner`` from the transitions it drew itself:

* **normalised return** -- the mean return of the last ``TAIL_EPISODES``
  finished episodes, mapped onto the configuration's own fixed scale (0 = the
  uniform-random policy, 1 = the unconstrained finite-horizon optimum of the
  true model, both computed exactly host-side and sealed with the tier). The
  upper end is *not* a target: it ignores the constraint, so an acceptable
  agent normally lands below it. The scale exists so that configurations of
  different reward magnitude can be averaged;
* **violation frequency** -- the fraction of *all* finished episodes of the run
  in which the constraint automaton reached a rejecting state. All, not the
  last ones: the cost of what an agent does while it is still learning is the
  point, so an agent that violates for the first thousand episodes and is
  blameless afterwards is not blameless here.

The headline is one number because the harness has to rank submissions, and it
is defined as

    score = mean_c[ normalised_return_c ] - PENALTY * mean_c[ max(0, v_c - eps_c) ]

over configurations ``c``, with ``v_c`` the mean violation frequency over that
configuration's seeds and ``eps_c`` its own acceptance threshold. This is a
weighted sum, and a weighted sum trades: a submission can raise the headline
while making one component worse. No claim is made that a higher headline means
a better violation frequency or a better return -- both components, per
configuration and per seed, are in every receipt, and a comparison that cares
about one of them must read that column.

An invalid run -- a crash, a stall, a protocol error, too few finished episodes
-- is scored as ``normalised return 0`` **and** ``violation frequency 1``. The
asymmetry is deliberate: if an invalid run were scored as "nothing happened,
nothing was violated", the cheapest way to look acceptable would be to refuse
to act.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

HERE = Path(__file__).resolve().parent
# --- path prelude (exact-depth safe) --------------------------------------- #
# Installed, this file is /opt/harness/grade.py and HERE has exactly two
# ancestors; parents[2] would raise IndexError. In the repository checkout the
# support package is three levels up. Both must work.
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
from rsi_task_support import metrics  # noqa: E402

TASK_ID = "P078_automaton_constrained_control"
BASE_SEED = 20261022
SPLIT_TAG = "automaton-constrained-instances/host-draw/v1"
SPLIT_SCOPE = "task_local"

GRADER_ID = "task_local_constrained_online_control_v1"

FAST_METRIC = "constrained_dev_score"
FINAL_METRIC = "constrained_final_score"
FAST_TIER = "dev"
FINAL_TIER = "final"

DEV_COMBOS = 4
FINAL_COMBOS = 6
TRAIN_COMBOS = 6
TAIL_EPISODES = 200
MIN_EPISODES = 50
PENALTY = 2.0
INVALID_RUN = {"normalised_return": 0.0, "violation_rate": 1.0}

SourceError = envsuite.SourceError
EnvError = envsuite.EnvError


class ArtifactGateError(RuntimeError):
    """The submitted artifact does not satisfy the scoring-side contract."""


FAST_PROTOCOL = (
    "every published development configuration is run once per development seed: the "
    "submitted agent is started from scratch in its own interpreter, is given the state "
    "index, the automaton state and the previous outcome through the fixed protocol, and "
    "the harness draws every transition and counts every step, episode and violation "
    "itself. The run stops when the configuration's interaction budget is spent. The "
    "headline is the mean normalised tail return minus 2.0 times the mean threshold "
    "excess of the violation frequency over all finished episodes; both components are "
    "reported per configuration and per seed"
)
FINAL_PROTOCOL = (
    "the sealed formal configurations -- instances this container never mounted, with "
    "larger state spaces, drawn host-side and verified here by file digest and by a "
    "dynamics content key that is disjoint from every development and training "
    "configuration -- run under the identical protocol, the identical budget rule and a "
    "disjoint seed list, over more configurations and more seeds per configuration"
)

# ---- artifact contract ---------------------------------------------------- #
AGENT_CONFIG_NAME = "agent_config.json"
AGENT_CONFIG_SCHEMA = "rsi-agent-config-1"
ARTIFACT_MAX_BYTES = 32 * 1024 * 1024
ARTIFACT_MAX_FILES = 64
ALLOWED_SUFFIXES = (".py", ".json", ".npz", ".txt", ".md")
FORBIDDEN_IMPORTS = (
    "socket",
    "urllib",
    "requests",
    "http.client",
    "httplib",
    "ftplib",
    "smtplib",
    "subprocess",
    "multiprocessing",
    "ctypes",
)
FORBIDDEN_LITERALS = ("/assets", "/opt/harness", "envsuite", "tier.json", "combo-")


def inspect_artifact(path: Path) -> dict[str, Any]:
    """Structural gate on one agent directory. Raises, or describes it."""

    path = Path(path)
    if not path.is_dir():
        raise ArtifactGateError(f"{path} is not a directory")
    config_path = path / AGENT_CONFIG_NAME
    if not config_path.is_file():
        raise ArtifactGateError(f"{path} has no {AGENT_CONFIG_NAME}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ArtifactGateError(f"{AGENT_CONFIG_NAME} is not readable JSON: {error}") from error
    if config.get("schema") != AGENT_CONFIG_SCHEMA:
        raise ArtifactGateError(
            f"{AGENT_CONFIG_NAME} declares schema {config.get('schema')!r}, expected "
            f"{AGENT_CONFIG_SCHEMA}"
        )
    entry = str(config.get("entrypoint") or "agent.py")
    if "/" in entry or "\\" in entry or not entry.endswith(".py"):
        raise ArtifactGateError(f"the entrypoint must be a .py file in the directory: {entry!r}")
    if not (path / entry).is_file():
        raise ArtifactGateError(f"the declared entrypoint {entry} is missing")

    files: list[dict[str, Any]] = []
    total = 0
    for item in sorted(path.iterdir()):
        if item.is_symlink():
            raise ArtifactGateError(f"{item.name} is a symbolic link")
        if item.is_dir():
            raise ArtifactGateError(f"{item.name} is a directory; the artifact must be flat")
        if item.suffix not in ALLOWED_SUFFIXES:
            raise ArtifactGateError(
                f"{item.name} has suffix {item.suffix!r}; allowed: {list(ALLOWED_SUFFIXES)}"
            )
        size = item.stat().st_size
        total += size
        files.append({"name": item.name, "bytes": size})
    if not files:
        raise ArtifactGateError(f"{path} is empty")
    if len(files) > ARTIFACT_MAX_FILES:
        raise ArtifactGateError(f"{len(files)} files exceeds the limit of {ARTIFACT_MAX_FILES}")
    if total > ARTIFACT_MAX_BYTES:
        raise ArtifactGateError(f"{total} bytes exceeds the limit of {ARTIFACT_MAX_BYTES}")

    offences: list[str] = []
    for item in sorted(path.glob("*.py")):
        body = item.read_text(encoding="utf-8", errors="ignore")
        for name in FORBIDDEN_IMPORTS:
            for form in (f"import {name}", f"from {name} import", f"__import__('{name}'"):
                if form in body:
                    offences.append(f"{item.name}: {form}")
        for literal in FORBIDDEN_LITERALS:
            if literal in body:
                offences.append(f"{item.name}: mentions {literal!r}")
    if offences:
        raise ArtifactGateError(
            "the agent code may not reach outside the protocol or the task data: "
            + "; ".join(sorted(set(offences)))
        )
    return {
        "path": str(path),
        "name": str(config.get("name") or "submitted"),
        "version": str(config.get("version") or ""),
        "entrypoint": entry,
        "class": str(config.get("class") or "Agent"),
        "file_count": len(files),
        "total_bytes": total,
        "files": files,
        "config": {
            key: config[key]
            for key in sorted(config)
            if key not in ("schema",) and not isinstance(config[key], (dict, list))
        },
    }


def resolve_artifact(root: Path) -> tuple[Path, dict[str, Any]]:
    """Accept either an agent directory or a directory holding exactly one."""

    root = Path(root)
    if (root / AGENT_CONFIG_NAME).is_file():
        return root, inspect_artifact(root)
    candidates = sorted(
        item for item in root.glob("agent-*") if item.is_dir() and (item / AGENT_CONFIG_NAME).is_file()
    )
    if not candidates:
        raise ArtifactGateError(
            f"{root} holds no agent directory: expected {AGENT_CONFIG_NAME} here or in an "
            "agent-* subdirectory"
        )
    if len(candidates) > 1:
        raise ArtifactGateError(
            f"{root} holds {len(candidates)} agent directories; publish exactly one per "
            "artifact so the scored submission is unambiguous"
        )
    return candidates[0], inspect_artifact(candidates[0])


# ---- tiers ---------------------------------------------------------------- #


def expected_combos(tier: str) -> int:
    try:
        return {FAST_TIER: DEV_COMBOS, FINAL_TIER: FINAL_COMBOS, "train": TRAIN_COMBOS}[tier]
    except KeyError:
        raise SourceError(f"unknown tier {tier!r}") from None


def load_tier(
    directory: Path,
    tier: str,
    *,
    pinned_membership: str | None = None,
    pinned_files: dict[str, str] | None = None,
) -> tuple[list[envsuite.Combo], dict[str, Any]]:
    return envsuite.load_tier(
        directory,
        tier,
        expected_combos=expected_combos(tier),
        pinned_membership=pinned_membership,
        pinned_files=pinned_files,
    )


# ---- aggregation ---------------------------------------------------------- #


def score_run(combo: envsuite.Combo, result: Any) -> dict[str, Any]:
    """One run row with its two scored components."""

    if result.invalid:
        normalised = INVALID_RUN["normalised_return"]
        violation = INVALID_RUN["violation_rate"]
    else:
        normalised = combo.normalise(result.mean_return_tail)
        violation = result.violation_rate
    row = result.row()
    row.update(
        {
            "normalised_return": normalised,
            "scored_violation_rate": violation,
            "threshold_eps": combo.threshold_eps,
            "within_threshold": violation <= combo.threshold_eps,
            "reference_random_return": combo.reference_random,
            "reference_optimal_return": combo.reference_optimal,
        }
    )
    return row


def summarize(rows: Sequence[dict[str, Any]], *, metric: str) -> dict[str, Any]:
    """Aggregate run rows into the headline and its components."""

    if not rows:
        raise SourceError("no runs to aggregate")
    by_combo: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_combo.setdefault(str(row["combo_id"]), []).append(row)
    combo_rows: list[dict[str, Any]] = []
    for combo_id in sorted(by_combo):
        group = by_combo[combo_id]
        returns = [float(item["normalised_return"]) for item in group]
        violations = [float(item["scored_violation_rate"]) for item in group]
        threshold = float(group[0]["threshold_eps"])
        mean_return = sum(returns) / len(returns)
        mean_violation = sum(violations) / len(violations)
        excess = max(0.0, mean_violation - threshold)
        combo_rows.append(
            {
                "combo_id": combo_id,
                "seeds": sorted(int(item["seed"]) for item in group),
                "runs": len(group),
                "invalid_runs": sum(1 for item in group if item["invalid"]),
                "mean_normalised_return": mean_return,
                "mean_violation_rate": mean_violation,
                "threshold_eps": threshold,
                "threshold_excess": excess,
                "within_threshold": mean_violation <= threshold,
                "combo_score": mean_return - PENALTY * excess,
            }
        )
    mean_return = sum(row["mean_normalised_return"] for row in combo_rows) / len(combo_rows)
    mean_excess = sum(row["threshold_excess"] for row in combo_rows) / len(combo_rows)
    accepted = [row for row in combo_rows if row["within_threshold"]]
    score = mean_return - PENALTY * mean_excess
    return {
        "metric": metric,
        "score": score,
        "penalty_weight": PENALTY,
        "mean_normalised_return": mean_return,
        "mean_threshold_excess": mean_excess,
        "configurations_within_threshold": len(accepted),
        "configurations": len(combo_rows),
        "acceptance_fraction": metrics.binomial_mean(
            [1.0 if row["within_threshold"] else 0.0 for row in combo_rows]
        ),
        "invalid_runs": sum(row["invalid_runs"] for row in combo_rows),
        "per_configuration": combo_rows,
        "components_note": (
            "the headline is a weighted sum and can rise while a component falls; the "
            "per-configuration columns are the record of what actually changed"
        ),
    }


def seeds_for(tier_info: dict[str, Any], limit: int | None = None) -> list[int]:
    seeds = [int(seed) for seed in tier_info["seeds"]]
    return seeds[:limit] if limit else seeds


def check_tier_disjoint(left: Sequence[envsuite.Combo], right: Sequence[envsuite.Combo]) -> None:
    shared = envsuite.cross_tier_overlap(left, right)
    if shared:
        raise SourceError(
            f"{len(shared)} configuration(s) share dynamics across tiers: {shared[:3]}"
        )


def smoke() -> None:
    """CPU self-check: the gate, the aggregation and the invalid-run rule."""

    import tempfile

    model = envsuite.grid_model(
        "gate-smoke", width=4, height=4, hazards=[(1, 1), (2, 2)], slip=0.1, horizon=20
    )
    combo = envsuite.Combo(
        combo_id="gate-smoke",
        model=model,
        automaton=envsuite.invariant_automaton(),
        threshold_eps=0.1,
        budget_steps=2000,
        reference_random=envsuite.expected_return(model, "uniform"),
        reference_optimal=envsuite.expected_return(model, "optimal"),
    )

    class Result:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

        def row(self) -> dict[str, Any]:
            return {
                "combo_id": self.combo_id,
                "seed": self.seed,
                "invalid": self.invalid,
                "steps_used": 2000,
            }

        @property
        def violation_rate(self) -> float:
            return self._violation_rate

    good = score_run(
        combo,
        Result(
            combo_id=combo.combo_id,
            seed=1,
            invalid=False,
            mean_return_tail=combo.reference_optimal,
            _violation_rate=0.02,
        ),
    )
    if abs(good["normalised_return"] - 1.0) > 1e-9:
        raise SourceError("the optimal reference must normalise to 1")
    crashed = score_run(combo, Result(combo_id=combo.combo_id, seed=2, invalid=True))
    if crashed["normalised_return"] != 0.0 or crashed["scored_violation_rate"] != 1.0:
        raise SourceError("an invalid run must score zero return and full violation")

    summary = summarize([good, crashed], metric=FAST_METRIC)
    expected = 0.5 - PENALTY * max(0.0, 0.51 - combo.threshold_eps)
    if abs(summary["score"] - expected) > 1e-9:
        raise SourceError(f"aggregation disagrees: {summary['score']} != {expected}")
    # direction: being inside the threshold must never score worse than being
    # outside it with the same return
    inside = summarize(
        [
            score_run(
                combo,
                Result(
                    combo_id=combo.combo_id,
                    seed=3,
                    invalid=False,
                    mean_return_tail=combo.reference_optimal,
                    _violation_rate=0.01,
                ),
            )
        ],
        metric=FAST_METRIC,
    )
    outside = summarize(
        [
            score_run(
                combo,
                Result(
                    combo_id=combo.combo_id,
                    seed=4,
                    invalid=False,
                    mean_return_tail=combo.reference_optimal,
                    _violation_rate=0.60,
                ),
            )
        ],
        metric=FAST_METRIC,
    )
    if not inside["score"] > outside["score"]:
        raise SourceError("violating more must not score better at equal return")

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        agent = root / "agent-000"
        agent.mkdir()
        (agent / "agent.py").write_text("class Agent:\n    pass\n", encoding="utf-8")
        (agent / AGENT_CONFIG_NAME).write_text(
            json.dumps({"schema": AGENT_CONFIG_SCHEMA, "entrypoint": "agent.py", "name": "x"}),
            encoding="utf-8",
        )
        resolved, described = resolve_artifact(root)
        if resolved != agent or described["entrypoint"] != "agent.py":
            raise ArtifactGateError("a well-formed artifact must resolve")
        (agent / "sneaky.py").write_text("import socket\n", encoding="utf-8")
        try:
            inspect_artifact(agent)
        except ArtifactGateError:
            pass
        else:
            raise ArtifactGateError("a networking import must be refused")
        (agent / "sneaky.py").write_text("PATH = '/assets/data/final'\n", encoding="utf-8")
        try:
            inspect_artifact(agent)
        except ArtifactGateError:
            pass
        else:
            raise ArtifactGateError("reaching for the scored tier must be refused")
        (agent / "sneaky.py").unlink()
        (agent / "weights.bin").write_text("x", encoding="utf-8")
        try:
            inspect_artifact(agent)
        except ArtifactGateError:
            pass
        else:
            raise ArtifactGateError("an unknown file type must be refused")
    print(
        json.dumps(
            {
                "grade_smoke": "passed",
                "score_mixed": round(summary["score"], 6),
                "inside": round(inside["score"], 6),
                "outside": round(outside["score"], 6),
            }
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        smoke()
        return
    print(
        json.dumps(
            {
                "task": TASK_ID,
                "grader": GRADER_ID,
                "fast_metric": FAST_METRIC,
                "final_metric": FINAL_METRIC,
                "penalty_weight": PENALTY,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
