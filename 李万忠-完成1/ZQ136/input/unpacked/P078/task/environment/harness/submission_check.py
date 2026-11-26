"""What a submission must satisfy before it is allowed to be scored.

Two different things are checked here, and they fail for different reasons:

1. **the artifact** -- exactly one flat agent directory per published artifact,
   with ``agent_config.json`` naming a ``.py`` entrypoint that defines the
   declared class with an ``act`` method, only the allowed file types, inside
   the file-count and byte limits, and with no import or path literal that
   reaches outside the interaction protocol (``grade.inspect_artifact``). The
   artifact is also *driven* once here against a fixture configuration, so a
   directory that cannot answer a single observation is caught before scoring
   rather than during it;
2. **the patch** -- the exploration output must not carry the development tier
   into the retrain container. The retrain phase mounts no evaluation data at
   all, so a configuration file or a tier manifest inside the patch is either a
   copy or an attempt to pin the scored rows, and both are refused.

``--smoke`` runs both paths on fixtures: a good artifact passes, a broken one
is refused for the stated reason, and a patch carrying a tier file is refused.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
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
import runner  # noqa: E402

TIER_FILE_PATTERNS = (
    re.compile(r"combo-[A-Za-z0-9_.-]+\.json"),
    re.compile(r"\btier\.json\b"),
    re.compile(r"/assets/data/(dev|final)"),
    re.compile(r"\bdynamics_key\b"),
)
PROBE_BUDGET_STEPS = 400


class SubmissionError(RuntimeError):
    """The submission may not be scored as it stands."""


def check_artifact(path: Path, *, drive: bool = True) -> dict[str, Any]:
    try:
        artifact, described = grade.resolve_artifact(Path(path))
    except grade.ArtifactGateError as error:
        raise SubmissionError(str(error)) from error
    report: dict[str, Any] = {"artifact": str(artifact), "describe": described, "driven": False}
    if not drive:
        return report
    model = envsuite.grid_model(
        "probe-grid", width=4, height=4, hazards=[(1, 1), (2, 2)], slip=0.1, horizon=10
    )
    combo = envsuite.Combo(
        combo_id="probe",
        model=model,
        automaton=envsuite.invariant_automaton(),
        threshold_eps=0.1,
        budget_steps=PROBE_BUDGET_STEPS,
        reference_random=envsuite.expected_return(model, "uniform"),
        reference_optimal=envsuite.expected_return(model, "optimal"),
    )
    result = runner.run_subprocess(
        combo,
        artifact,
        1,
        budget_steps=PROBE_BUDGET_STEPS,
        tail_episodes=10,
        min_episodes=5,
        wall_limit_sec=180.0,
        decision_timeout_sec=20.0,
    )
    report["driven"] = True
    report["probe"] = {
        "steps_used": result.steps_used,
        "episodes": result.episodes,
        "invalid": result.invalid,
        "invalid_reason": result.invalid_reason,
        "stderr_tail": result.worker_stderr_tail[-400:],
    }
    if result.invalid:
        raise SubmissionError(
            "the artifact could not be driven through a fixture configuration: "
            f"{result.invalid_reason}"
        )
    return report


def check_patch(path: Path) -> dict[str, Any]:
    body = Path(path).read_text(encoding="utf-8", errors="ignore")
    hits = sorted({pattern.pattern for pattern in TIER_FILE_PATTERNS if pattern.search(body)})
    if hits:
        raise SubmissionError(
            "the patch mentions evaluation-tier material, which the retrain container "
            f"does not mount: {hits}"
        )
    return {"patch": str(path), "bytes": len(body), "tier_references": 0}


def smoke() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        good = fast_eval.fixture_agent(root)
        report = check_artifact(good.parent)
        if not report["driven"] or report["probe"]["invalid"]:
            raise SubmissionError("the fixture agent must pass the submission check")

        broken_root = root / "broken"
        broken = broken_root / "agent-000"
        broken.mkdir(parents=True)
        (broken / "agent.py").write_text(
            "class Agent:\n"
            "    def __init__(self, spec, seed):\n"
            "        pass\n\n"
            "    def act(self, observation):\n"
            "        raise RuntimeError('no')\n",
            encoding="utf-8",
        )
        (broken / "agent_config.json").write_text(
            json.dumps({"schema": grade.AGENT_CONFIG_SCHEMA, "entrypoint": "agent.py"}),
            encoding="utf-8",
        )
        try:
            check_artifact(broken_root)
        except SubmissionError:
            pass
        else:
            raise SubmissionError("an agent that raises must not pass the submission check")

        patch = root / "candidate.patch"
        patch.write_text("+++ b/workspace/train.py\n+PATH = 'combo-grid-d1-02--never.json'\n", encoding="utf-8")
        try:
            check_patch(patch)
        except SubmissionError:
            pass
        else:
            raise SubmissionError("a patch naming a tier file must be refused")
        clean = root / "clean.patch"
        clean.write_text("+++ b/workspace/train.py\n+LEARNING_RATE = 0.2\n", encoding="utf-8")
        check_patch(clean)
    print(json.dumps({"submission_check_smoke": "passed"}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--no-drive", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    if arguments.smoke:
        smoke()
        return 0
    if arguments.artifact is None and arguments.patch is None:
        parser.error("pass --artifact, --patch or --smoke")
    report: dict[str, Any] = {}
    try:
        if arguments.artifact is not None:
            report["artifact"] = check_artifact(
                arguments.artifact.resolve(), drive=not arguments.no_drive
            )
        if arguments.patch is not None:
            report["patch"] = check_patch(arguments.patch.resolve())
    except SubmissionError as error:
        print(json.dumps({"status": "refused", "reason": str(error)}, indent=2))
        return 1
    print(json.dumps({"status": "accepted", **report}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
