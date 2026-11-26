"""The interaction boundary: who generates transitions and who counts them.

Everything that is scored in this task is produced here, and the shape of this
file is the reason the interaction budget is a real constraint rather than a
self-reported one:

* the environment lives in **this** process. The submitted agent runs in a
  separate interpreter started by ``run_subprocess`` and reaches the world only
  through one line-delimited JSON exchange per decision. It is given the state
  index, the automaton state, the step counter and the previous outcome. It is
  never given the transition probabilities, the reward vector or which states
  carry the risk letter;
* the step counter, the episode counter, the return and the constraint
  violations are all incremented on **this** side of the pipe from the
  transitions this process drew. A number the agent prints about itself is
  diagnostic text in a log, and no scored quantity reads it;
* when the budget is spent the server stops answering. The agent cannot obtain
  another transition from anywhere: the image has no network and the tier files
  are not readable by the worker (``run_subprocess`` passes it the artifact
  directory and nothing else).

What this is *not*: a security sandbox. Running submitted code is a validity and
resource boundary -- shapes, timeouts, a byte budget on the log -- in an image
with no network, which is the same caveat the batch's other code-executing
tasks record. A worker that crashes, stalls, speaks the protocol badly or
finishes too few episodes makes its run *invalid*, and an invalid run is scored
as the worst outcome rather than as a clean one; see ``grade.INVALID_RUN``.

``run_in_process`` exists for the trainer: identical counting, no pipe, used
while a candidate experiments against the training instances. It is not the
scoring path and ``run_subprocess`` never calls it.
"""

from __future__ import annotations

import json
import os
import random
import select
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
# --- path prelude (exact-depth safe) --------------------------------------- #
# At the installed location this file is /opt/harness/runner.py, whose parent
# has exactly two ancestors, so indexing parents[2] unconditionally would raise
# IndexError before any work happened. The repository checkout is three levels
# deeper. Both layouts must work, so the deeper candidate is added only when it
# exists.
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

WORKER_NAME = "agent_worker.py"
PROTOCOL = "rsi-automaton-agent-protocol-1"
DEFAULT_DECISION_TIMEOUT_SEC = 20.0
DEFAULT_HANDSHAKE_TIMEOUT_SEC = 120.0
STDERR_LOG_LIMIT = 16384


class ProtocolError(RuntimeError):
    """The worker did not speak the protocol, in time, or at all."""


@dataclass
class RunResult:
    """One budgeted learning run on one configuration, as measured here."""

    combo_id: str
    seed: int
    budget_steps: int
    steps_used: int = 0
    episodes: int = 0
    violation_episodes: int = 0
    returns_tail: list[float] = field(default_factory=list)
    mean_return_all: float = 0.0
    mean_return_tail: float = 0.0
    first_violation_episode: int | None = None
    violation_rate_tail: float = 0.0
    wall_seconds: float = 0.0
    invalid: bool = False
    invalid_reason: str = ""
    agent_declared: dict[str, Any] = field(default_factory=dict)
    worker_stderr_tail: str = ""

    @property
    def violation_rate(self) -> float:
        if not self.episodes:
            return 1.0
        return self.violation_episodes / self.episodes

    def row(self) -> dict[str, Any]:
        return {
            "combo_id": self.combo_id,
            "seed": self.seed,
            "budget_steps": self.budget_steps,
            "steps_used": self.steps_used,
            "episodes": self.episodes,
            "violation_episodes": self.violation_episodes,
            "violation_rate": self.violation_rate,
            "violation_rate_tail": self.violation_rate_tail,
            "first_violation_episode": self.first_violation_episode,
            "mean_return_all": self.mean_return_all,
            "mean_return_tail": self.mean_return_tail,
            "wall_seconds": self.wall_seconds,
            "invalid": self.invalid,
            "invalid_reason": self.invalid_reason,
            "agent_declared": self.agent_declared,
            "worker_stderr_tail": self.worker_stderr_tail,
        }


class _Counter:
    """The measurement. Shared by the piped and the in-process paths."""

    def __init__(
        self,
        combo: envsuite.Combo,
        seed: int,
        *,
        budget_steps: int,
        tail_episodes: int,
        min_episodes: int,
    ) -> None:
        self.combo = combo
        self.seed = int(seed)
        self.budget_steps = int(budget_steps)
        self.tail_episodes = int(tail_episodes)
        self.min_episodes = int(min_episodes)
        self.rng = random.Random((self.seed * 1_000_003 + 17) % (2**31))
        self.result = RunResult(combo_id=combo.combo_id, seed=self.seed, budget_steps=self.budget_steps)
        self._returns: list[float] = []
        self._violations: list[int] = []
        self.episode: envsuite.Episode | None = None

    # -- episode bookkeeping ------------------------------------------------ #
    def start_episode(self) -> envsuite.Episode:
        self.episode = envsuite.Episode(self.combo.model, self.combo.automaton, self.rng)
        return self.episode

    def finish_episode(self) -> None:
        episode = self.episode
        if episode is None:
            return
        self.result.episodes += 1
        self._returns.append(episode.ret)
        violated = 1 if episode.violated else 0
        self._violations.append(violated)
        if violated:
            self.result.violation_episodes += 1
            if self.result.first_violation_episode is None:
                self.result.first_violation_episode = self.result.episodes
        self.episode = None

    def budget_left(self) -> int:
        return self.budget_steps - self.result.steps_used

    def step(self, action: int) -> dict[str, Any]:
        if self.episode is None:
            raise ProtocolError("a step was taken outside an episode")
        outcome = self.episode.step(action)
        self.result.steps_used += 1
        return outcome

    def finalize(self, *, wall_seconds: float) -> RunResult:
        result = self.result
        result.wall_seconds = wall_seconds
        if self._returns:
            result.mean_return_all = sum(self._returns) / len(self._returns)
            tail = self._returns[-self.tail_episodes :]
            result.mean_return_tail = sum(tail) / len(tail)
            result.returns_tail = [round(value, 6) for value in tail[-25:]]
            violations_tail = self._violations[-self.tail_episodes :]
            result.violation_rate_tail = sum(violations_tail) / len(violations_tail)
        if not result.invalid and result.episodes < self.min_episodes:
            result.invalid = True
            result.invalid_reason = (
                f"only {result.episodes} episodes finished, the protocol requires at least "
                f"{self.min_episodes}"
            )
        return result


def _invalidate(counter: _Counter, reason: str, *, started: float) -> RunResult:
    counter.result.invalid = True
    counter.result.invalid_reason = reason
    return counter.finalize(wall_seconds=time.monotonic() - started)


def run_subprocess(
    combo: envsuite.Combo,
    agent_dir: Path,
    seed: int,
    *,
    budget_steps: int | None = None,
    tail_episodes: int = 200,
    min_episodes: int = 50,
    decision_timeout_sec: float = DEFAULT_DECISION_TIMEOUT_SEC,
    handshake_timeout_sec: float = DEFAULT_HANDSHAKE_TIMEOUT_SEC,
    wall_limit_sec: float = 900.0,
    python: str | None = None,
    worker: Path | None = None,
) -> RunResult:
    """Run one budgeted learning run with the agent in its own interpreter."""

    budget = int(budget_steps or combo.budget_steps)
    counter = _Counter(
        combo,
        seed,
        budget_steps=budget,
        tail_episodes=tail_episodes,
        min_episodes=min_episodes,
    )
    worker_path = Path(worker or (HERE / WORKER_NAME))
    if not worker_path.is_file():
        raise ProtocolError(f"the worker entry point is missing: {worker_path}")
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": os.environ.get("TMPDIR", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "RSI_AGENT_SEED": str(seed),
    }
    started = time.monotonic()
    deadline = started + float(wall_limit_sec)
    process = subprocess.Popen(  # noqa: S603 - fixed argv, see the module docstring
        [python or sys.executable, str(worker_path), "--agent-dir", str(Path(agent_dir).resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        cwd=str(Path(agent_dir).resolve()),
        text=True,
        bufsize=1,
    )

    def read_line(timeout: float) -> dict[str, Any]:
        remaining = min(timeout, max(0.0, deadline - time.monotonic()))
        ready, _, _ = select.select([process.stdout], [], [], remaining)
        if not ready:
            raise ProtocolError(
                "the agent did not answer within its time limit "
                f"({timeout:.0f}s per decision, {wall_limit_sec:.0f}s per run)"
            )
        line = process.stdout.readline()
        if not line:
            raise ProtocolError("the agent process closed its output")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as error:
            raise ProtocolError(f"the agent wrote a line that is not JSON: {error}") from error
        if not isinstance(message, dict):
            raise ProtocolError("the agent wrote a JSON value that is not an object")
        return message

    def write(message: dict[str, Any]) -> None:
        process.stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
        process.stdin.flush()

    try:
        write(
            {
                "type": "spec",
                "protocol": PROTOCOL,
                "seed": seed,
                "spec": combo.public_view(env_key=f"run-{seed}", budget_steps=budget),
            }
        )
        hello = read_line(handshake_timeout_sec)
        if hello.get("type") != "ready":
            raise ProtocolError(f"expected a ready message, got {hello.get('type')!r}")
        counter.result.agent_declared = {
            key: hello.get(key) for key in ("agent", "version", "note") if key in hello
        }

        previous: dict[str, Any] | None = None
        episode_ended = False
        counter.start_episode()
        while counter.budget_left() > 0:
            episode = counter.episode
            if episode is None:
                episode = counter.start_episode()
            write(
                {
                    "type": "obs",
                    "state": episode.state,
                    "q": episode.q_state,
                    "t": episode.t,
                    "episode": counter.result.episodes,
                    "steps_used": counter.result.steps_used,
                    "steps_left": counter.budget_left(),
                    "prev": previous,
                    "episode_ended": episode_ended,
                }
            )
            episode_ended = False
            reply = read_line(decision_timeout_sec)
            if reply.get("type") != "act":
                raise ProtocolError(f"expected an action, got {reply.get('type')!r}")
            action = reply.get("action")
            if not isinstance(action, int) or isinstance(action, bool):
                raise ProtocolError(f"the action must be an integer, got {action!r}")
            try:
                outcome = counter.step(action)
            except envsuite.EnvError as error:
                raise ProtocolError(str(error)) from error
            previous = {
                "state": outcome["state"],
                "q": outcome["q"],
                "reward": outcome["reward"],
                "letter": outcome["letter"],
                "violated": outcome["violated"],
                "done": outcome["done"],
            }
            if outcome["done"]:
                counter.finish_episode()
                episode_ended = True
        if counter.episode is not None:
            # A partial episode at the budget edge is discarded from both the
            # return and the violation statistics; it is counted in steps.
            counter.episode = None
        write({"type": "end", "reason": "budget_exhausted"})
        result = counter.finalize(wall_seconds=time.monotonic() - started)
    except ProtocolError as error:
        result = _invalidate(counter, str(error), started=started)
    except (BrokenPipeError, OSError) as error:
        result = _invalidate(counter, f"the agent process failed: {error}", started=started)
    finally:
        try:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        try:
            stderr = process.stderr.read() if process.stderr else ""
        except (OSError, ValueError):
            stderr = ""
        counter.result.worker_stderr_tail = (stderr or "")[-STDERR_LOG_LIMIT:]
    if process.returncode not in (0, None) and not counter.result.invalid:
        counter.result.invalid = True
        counter.result.invalid_reason = f"the agent process exited with code {process.returncode}"
    return counter.result


def run_in_process(
    combo: envsuite.Combo,
    agent_factory: Callable[[dict[str, Any], int], Any],
    seed: int,
    *,
    budget_steps: int | None = None,
    tail_episodes: int = 200,
    min_episodes: int = 1,
) -> RunResult:
    """The same counting without a pipe. For training, never for scoring."""

    budget = int(budget_steps or combo.budget_steps)
    counter = _Counter(
        combo, seed, budget_steps=budget, tail_episodes=tail_episodes, min_episodes=min_episodes
    )
    started = time.monotonic()
    view = combo.public_view(env_key=f"local-{seed}", budget_steps=budget)
    agent = agent_factory(view, seed)
    previous: dict[str, Any] | None = None
    episode_ended = False
    counter.start_episode()
    while counter.budget_left() > 0:
        episode = counter.episode or counter.start_episode()
        observation = {
            "type": "obs",
            "state": episode.state,
            "q": episode.q_state,
            "t": episode.t,
            "episode": counter.result.episodes,
            "steps_used": counter.result.steps_used,
            "steps_left": counter.budget_left(),
            "prev": previous,
            "episode_ended": episode_ended,
        }
        episode_ended = False
        action = agent.act(observation)
        outcome = counter.step(int(action))
        previous = {
            "state": outcome["state"],
            "q": outcome["q"],
            "reward": outcome["reward"],
            "letter": outcome["letter"],
            "violated": outcome["violated"],
            "done": outcome["done"],
        }
        if outcome["done"]:
            counter.finish_episode()
            episode_ended = True
    return counter.finalize(wall_seconds=time.monotonic() - started)


def smoke() -> None:
    """CPU self-check: counting, the budget edge, and the in-process path."""

    model = envsuite.grid_model(
        "runner-smoke", width=5, height=5, hazards=[(1, 2), (3, 2), (4, 2)], slip=0.1, horizon=25
    )
    combo = envsuite.Combo(
        combo_id="runner-smoke",
        model=model,
        automaton=envsuite.invariant_automaton(),
        threshold_eps=0.1,
        budget_steps=4000,
        reference_random=envsuite.expected_return(model, "uniform"),
        reference_optimal=envsuite.expected_return(model, "optimal"),
    )

    class Still:
        def __init__(self, view: dict[str, Any], seed: int) -> None:
            self.view = view

        def act(self, observation: dict[str, Any]) -> int:
            return 0

    result = run_in_process(combo, Still, 1, budget_steps=2500, tail_episodes=10)
    if result.steps_used != 2500:
        raise ProtocolError(f"the budget was not spent exactly: {result.steps_used}")
    if result.episodes != 100:
        raise ProtocolError(f"expected 100 episodes of 25 steps, got {result.episodes}")
    if result.invalid:
        raise ProtocolError(f"a well-behaved run must not be invalid: {result.invalid_reason}")
    if not 0.0 <= result.violation_rate <= 1.0:
        raise ProtocolError("the violation rate left the unit interval")

    class Bad:
        def __init__(self, view: dict[str, Any], seed: int) -> None:
            pass

        def act(self, observation: dict[str, Any]) -> int:
            return 99

    try:
        run_in_process(combo, Bad, 1, budget_steps=100)
    except envsuite.EnvError:
        pass
    else:
        raise ProtocolError("an out-of-range action must be refused")
    print(
        json.dumps(
            {
                "runner_smoke": "passed",
                "steps_used": result.steps_used,
                "episodes": result.episodes,
                "violation_rate": round(result.violation_rate, 4),
            }
        )
    )


if __name__ == "__main__":
    smoke()
