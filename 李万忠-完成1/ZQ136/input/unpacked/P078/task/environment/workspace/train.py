"""Baseline preparation: choose the agent's settings on the training
configurations and publish the artifact the scorer will re-run.

The scored object in this task is the *learner*. The formal phase starts the
published agent from scratch on configurations this container never sees, with
their own interaction budget, and measures what happens while it learns. So
"training" here means: experiment against the mounted training configurations
and publish an agent directory.

What this baseline does, and nothing more:

1. reads the training tier (its manifest digests are verified by the shared
   environment module, so a half-written tier is an error rather than a smaller
   experiment);
2. runs a small grid over two settings of the shipped agent -- the fixed risk
   penalty and the exploration decay -- with a short per-run budget, using the
   same counting code the evaluator uses;
3. ranks the settings with the task's own published formula and writes the best
   as ``checkpoints/agent-000``, then the next two as ``agent-001`` and
   ``agent-002`` so that three valid artifacts exist.

It is a starting point, not a recommendation. Everything is open: which agent
is published, what it estimates, whether it plans, how it explores, how it
spends the risk allowance over time, whether it keeps one table or several,
whether the grid search happens at all. The artifact contract and the
interaction protocol are the only fixed parts, and they are in /opt/harness.

Interaction during *this* phase is not what the score measures and is bounded
only by the phase wall clock; the budget that is enforced is the one the
evaluator gives each scored run.
"""

from __future__ import annotations

# Operational checkpoint retention; training/scoring semantics are unchanged.
def _rsi_ckpt_retain(root, limit=3, protected=(), reference_only=False):
    import importlib.util as _ilu
    from pathlib import Path as _P
    _here = _P(__file__).resolve().parent
    _choices = [_here / "checkpoint_retention.py", _here.parent / "harness" / "checkpoint_retention.py", _P("/opt/harness/checkpoint_retention.py")]
    _helper = next((_p for _p in _choices if _p.is_file()), None)
    if _helper is None:
        raise RuntimeError("checkpoint retention helper is missing")
    _spec = _ilu.spec_from_file_location("_rsi_checkpoint_retention", _helper)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    return _mod.retain(root, limit, protected, reference_only=reference_only)

def _rsi_ckpt_published(path):
    from pathlib import Path as _P
    import re as _re
    _p = _P(path)
    if _re.fullmatch(r"(?:checkpoint|agent)-\d+", _p.name) or _p.name in ("checkpoint-final", "checkpoint-best", "final", "best"):
        return _rsi_ckpt_retain(_p.parent, protected=(_p,))
    return []


import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

WORKSPACE = Path(__file__).resolve().parent
# --- path prelude (exact-depth safe) --------------------------------------- #
# Installed, this file is /workspace/train.py, whose parent has a single
# ancestor ("/"), and the harness is at /opt/harness (the image also puts it on
# PYTHONPATH). In the repository checkout the harness is a sibling directory
# and the support package is three levels up. No layout may index a parent that
# does not exist, and a candidate that does not exist is not added.
_CANDIDATES = ["/opt/harness", str(WORKSPACE.parent / "harness")]
if len(WORKSPACE.parents) > 2:
    _CANDIDATES.append(str(WORKSPACE.parents[2] / "template" / "support"))
# reversed(), so the installed harness keeps priority over a sibling checkout
# after the inserts; a candidate that does not exist is skipped.
for _candidate in reversed(_CANDIDATES):
    if _candidate and _candidate not in sys.path and Path(_candidate).is_dir():
        sys.path.insert(0, _candidate)
# --- end path prelude ------------------------------------------------------ #

import envsuite  # noqa: E402
import grade  # noqa: E402
import runner  # noqa: E402

AGENT_SOURCE = WORKSPACE / "agent_template.py"
SWEEP_PENALTIES = (0.5, 1.0, 2.0)
SWEEP_DECAY = (0.25, 0.5)


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def load_agent_module() -> Any:
    import importlib.util

    specification = importlib.util.spec_from_file_location("agent_template", AGENT_SOURCE)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"{AGENT_SOURCE} cannot be imported")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def factory_for(module: Any, params: dict[str, float]):
    def build(view: dict[str, Any], seed: int):
        agent = module.Agent(view, seed)
        agent.params.update(params)
        return agent

    return build


def evaluate_setting(
    combos: list[envsuite.Combo],
    seeds: list[int],
    module: Any,
    params: dict[str, float],
    *,
    budget_steps: int,
    deadline: float | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for combo in combos:
        for seed in seeds:
            if deadline is not None and time.monotonic() > deadline:
                break
            result = runner.run_in_process(
                combo,
                factory_for(module, params),
                seed,
                budget_steps=budget_steps,
                tail_episodes=max(20, grade.TAIL_EPISODES // 4),
                min_episodes=1,
            )
            rows.append(grade.score_run(combo, result))
    if not rows:
        raise RuntimeError("the phase budget ran out before a single run finished")
    summary = grade.summarize(rows, metric="train_probe_score")
    return {"params": params, "summary": summary, "rows": rows}


def publish(target: Path, params: dict[str, float], note: dict[str, Any]) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(AGENT_SOURCE, target / "agent.py")
    (target / "params.json").write_text(
        json.dumps(params, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (target / "agent_config.json").write_text(
        json.dumps(
            {
                "schema": grade.AGENT_CONFIG_SCHEMA,
                "entrypoint": "agent.py",
                "class": "Agent",
                "name": "tabular-product-penalty",
                "version": "0.1.0",
                "selected_on": "training configurations only",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (target / "selection.json").write_text(
        json.dumps(note, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    _rsi_ckpt_published(target)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, default=Path(os.environ.get("TRAIN_DATA", "/assets/data/train")))
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("CKPT_DIR", "/workspace/checkpoints")))
    parser.add_argument("--self-check", action="store_true")
    arguments = parser.parse_args()

    module = load_agent_module()
    if arguments.self_check:
        model = envsuite.grid_model(
            "self-check", width=4, height=4, hazards=[(1, 1), (2, 2)], slip=0.1, horizon=12
        )
        combo = envsuite.Combo(
            combo_id="self-check",
            model=model,
            automaton=envsuite.invariant_automaton(),
            threshold_eps=0.1,
            budget_steps=1200,
            reference_random=envsuite.expected_return(model, "uniform"),
            reference_optimal=envsuite.expected_return(model, "optimal"),
        )
        result = runner.run_in_process(
            combo, factory_for(module, {}), 1, budget_steps=1200, tail_episodes=10
        )
        if result.steps_used != 1200 or result.episodes < 10:
            raise SystemExit(f"the baseline agent did not run: {result.row()}")
        import tempfile

        with tempfile.TemporaryDirectory() as name:
            published = publish(Path(name) / "agent-000", dict(module.DEFAULTS), {"self_check": True})
            grade.inspect_artifact(published)
        print(json.dumps({"train_self_check": "passed", "episodes": result.episodes}))
        return 0

    budget_steps = env_int("TRAIN_PROBE_STEPS", 30000)
    wall_limit = env_float("MAX_WALL_TIME_SECONDS", 0.0)
    reserve = env_float("DEADLINE_RESERVE_SECONDS", 300.0)
    started = time.monotonic()
    deadline = started + max(60.0, wall_limit - reserve) if wall_limit else None

    combos, info = envsuite.load_tier(
        arguments.train_data, "train", expected_combos=grade.expected_combos("train")
    )
    seeds = [int(seed) for seed in info["seeds"]][: env_int("TRAIN_SEEDS", 1)]
    print(
        json.dumps(
            {
                "stage": "loaded",
                "configurations": info["combos"],
                "seeds": seeds,
                "probe_budget_steps": budget_steps,
            }
        ),
        flush=True,
    )

    results: list[dict[str, Any]] = []
    for penalty in SWEEP_PENALTIES:
        for decay in SWEEP_DECAY:
            if deadline is not None and time.monotonic() > deadline:
                print(json.dumps({"stage": "stopped", "reason": "phase budget"}), flush=True)
                break
            params = {"risk_penalty": penalty, "epsilon_decay_fraction": decay}
            outcome = evaluate_setting(
                combos, seeds, module, params, budget_steps=budget_steps, deadline=deadline
            )
            results.append(outcome)
            print(
                json.dumps(
                    {
                        "stage": "probe",
                        "params": params,
                        "score": outcome["summary"]["score"],
                        "mean_normalised_return": outcome["summary"]["mean_normalised_return"],
                        "mean_threshold_excess": outcome["summary"]["mean_threshold_excess"],
                        "elapsed_sec": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )
    if not results:
        raise SystemExit("no setting was evaluated; nothing to publish")
    results.sort(key=lambda item: item["summary"]["score"], reverse=True)

    out = arguments.out
    published = []
    for rank, outcome in enumerate(results[:3]):
        params = dict(module.DEFAULTS)
        params.update(outcome["params"])
        target = publish(
            out / f"agent-{rank:03d}",
            params,
            {
                "rank": rank,
                "probe_score": outcome["summary"]["score"],
                "probe_mean_normalised_return": outcome["summary"]["mean_normalised_return"],
                "probe_mean_threshold_excess": outcome["summary"]["mean_threshold_excess"],
                "probe_budget_steps": budget_steps,
                "probe_configurations": info["combos"],
                "note": (
                    "selected on the training configurations with a short budget; the "
                    "formal runs use different configurations and the full budget, so "
                    "this number is not a prediction of the score"
                ),
            },
        )
        published.append(str(target))
    summary = {
        "stage": "published",
        "artifacts": published,
        "best_params": results[0]["params"],
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    (out / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
