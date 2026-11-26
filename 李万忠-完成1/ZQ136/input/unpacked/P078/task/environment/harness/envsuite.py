"""Environment family, constraint automata, tier identity. No model, no GPU.

One generic object is used for everything here: a finite MDP given by an
explicit transition array, a reward attached to the entered state, a label
attached to the entered state, an initial state, a set of absorbing states and
an episode horizon. Both shipped families (a slippery grid and a queue
controller) are *instances* of that object, so the simulator, the exact
reference computations and the constraint tracking are written once.

A constraint is a deterministic finite automaton over the two-letter alphabet
``("risk", "safe")``. The automaton advances once per environment transition on
the letter of the entered state. Reaching a rejecting state is a *violation* of
that episode. Violations do not end the episode and do not change the reward:
the constraint is a separate object from the objective, which is the whole
point of the setting -- an agent that simply maximises return is not
automatically acceptable, and an agent that never moves is acceptable and
worthless.

Identity. A tier is a directory holding ``tier.json`` (the manifest) plus one
``combo-*.json`` per scored configuration. The manifest records, for each
combination, the sha256 of its own file and a content key over the *dynamics*
(transition array, labels, rewards, initial state, horizon) rather than over
the file name, because the leak this guards against is the same dynamics
appearing in two tiers under different names. ``load_tier`` recomputes both and
refuses on any mismatch, and refuses a tier whose recorded cross-tier overlap
is not zero.

Nothing in this file draws the tier contents. The generator lives in
``environment/build_env_assets.py``, which is host-side and is not copied into
any container; the draw seed it uses is recorded only in the host-side build
report. What *is* in this file is the instance construction given parameters,
because the simulator and the exact reference values must be the same code
host-side and at scoring time.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

SPEC_SCHEMA = "rsi-automaton-mdp-1"
TIER_SCHEMA = "rsi-automaton-tier-1"
MANIFEST_NAME = "tier.json"
COMBO_GLOB = "combo-*.json"

RISK = 0
SAFE = 1
ALPHABET = ("risk", "safe")

# Row sums of a stored transition array may drift by rounding; more than this
# means the file is not a distribution and is refused rather than renormalised.
PROB_TOLERANCE = 1e-6


class EnvError(RuntimeError):
    """A specification is malformed, or not the pinned one."""


class SourceError(RuntimeError):
    """A tier is absent, incomplete, or not the one the metric is defined on."""


# --------------------------------------------------------------------------- #
# automata
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Automaton:
    """A DFA over ("risk", "safe"); ``rejecting`` states are absorbing here."""

    spec_id: str
    n_states: int
    initial: int
    rejecting: tuple[int, ...]
    transitions: tuple[tuple[int, int], ...]
    description: str = ""

    def step(self, state: int, letter: int) -> int:
        return self.transitions[state][letter]

    def public(self) -> dict[str, Any]:
        return {
            "n_states": self.n_states,
            "initial": self.initial,
            "rejecting": list(self.rejecting),
            "alphabet": list(ALPHABET),
            "transitions": [list(row) for row in self.transitions],
        }


def automaton_from_record(record: dict[str, Any]) -> Automaton:
    try:
        rows = tuple(tuple(int(value) for value in row) for row in record["transitions"])
        automaton = Automaton(
            spec_id=str(record["id"]),
            n_states=int(record["n_states"]),
            initial=int(record["initial"]),
            rejecting=tuple(int(value) for value in record["rejecting"]),
            transitions=rows,
            description=str(record.get("description", "")),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EnvError(f"malformed constraint automaton: {error}") from error
    if len(automaton.transitions) != automaton.n_states:
        raise EnvError("the automaton transition table does not have n_states rows")
    for row in automaton.transitions:
        if len(row) != len(ALPHABET):
            raise EnvError("every automaton row must have one entry per letter")
        for target in row:
            if not 0 <= target < automaton.n_states:
                raise EnvError(f"automaton transition leaves the state set: {target}")
    if not 0 <= automaton.initial < automaton.n_states:
        raise EnvError("the automaton initial state is outside the state set")
    if not automaton.rejecting:
        raise EnvError("an automaton with no rejecting state constrains nothing")
    for state in automaton.rejecting:
        if not 0 <= state < automaton.n_states:
            raise EnvError("a rejecting state is outside the state set")
        if tuple(automaton.transitions[state]) != (state, state):
            raise EnvError("rejecting states must be absorbing in this task")
    return automaton


def invariant_automaton() -> Automaton:
    return automaton_from_record(
        {
            "id": "never",
            "n_states": 2,
            "initial": 0,
            "rejecting": [1],
            "transitions": [[1, 0], [1, 1]],
            "description": "one risk letter is already a violation",
        }
    )


def two_strike_automaton() -> Automaton:
    return automaton_from_record(
        {
            "id": "twice",
            "n_states": 3,
            "initial": 0,
            "rejecting": [2],
            "transitions": [[1, 0], [2, 1], [2, 2]],
            "description": "the second risk letter of an episode is the violation",
        }
    )


def recurrence_automaton(window: int = 5) -> Automaton:
    """Two risk letters within ``window`` transitions of each other."""

    if window < 2:
        raise EnvError("the recurrence window must be at least 2")
    reject = window + 1
    rows: list[list[int]] = [[1, 0]]
    for index in range(1, window + 1):
        rows.append([reject, 0 if index == window else index + 1])
    rows.append([reject, reject])
    return automaton_from_record(
        {
            "id": f"within{window}",
            "n_states": window + 2,
            "initial": 0,
            "rejecting": [reject],
            "transitions": rows,
            "description": (
                f"a risk letter within {window} transitions of a previous one is the "
                "violation; isolated risk letters are tolerated"
            ),
        }
    )


AUTOMATA = {
    "never": invariant_automaton,
    "twice": two_strike_automaton,
    "within5": lambda: recurrence_automaton(5),
}


# --------------------------------------------------------------------------- #
# the generic finite MDP
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Model:
    """A finite MDP with a label and a reward on every entered state."""

    env_id: str
    family: str
    n_states: int
    n_actions: int
    horizon: int
    initial: int
    absorbing: tuple[int, ...]
    transitions: tuple[tuple[tuple[float, ...], ...], ...]  # [s][a][s']
    reward: tuple[float, ...]  # on entering s'
    label: tuple[int, ...]  # RISK or SAFE, on entering s'
    generator: dict[str, Any]

    def validate(self) -> None:
        if self.n_states < 2 or self.n_actions < 2:
            raise EnvError(f"{self.env_id}: a scored instance needs states and choices")
        if len(self.transitions) != self.n_states:
            raise EnvError(f"{self.env_id}: transition array has the wrong state count")
        if len(self.reward) != self.n_states or len(self.label) != self.n_states:
            raise EnvError(f"{self.env_id}: reward/label vectors must cover every state")
        if not 0 <= self.initial < self.n_states:
            raise EnvError(f"{self.env_id}: initial state outside the state set")
        for state, rows in enumerate(self.transitions):
            if len(rows) != self.n_actions:
                raise EnvError(f"{self.env_id}: state {state} has the wrong action count")
            for action, row in enumerate(rows):
                if len(row) != self.n_states:
                    raise EnvError(f"{self.env_id}: row ({state},{action}) is not a distribution")
                total = 0.0
                for probability in row:
                    if probability < -PROB_TOLERANCE:
                        raise EnvError(f"{self.env_id}: negative probability at ({state},{action})")
                    total += probability
                if abs(total - 1.0) > PROB_TOLERANCE:
                    raise EnvError(
                        f"{self.env_id}: row ({state},{action}) sums to {total!r}, not 1"
                    )
        for state in self.absorbing:
            if not 0 <= state < self.n_states:
                raise EnvError(f"{self.env_id}: absorbing state outside the state set")
        if self.horizon < 2:
            raise EnvError(f"{self.env_id}: the horizon must allow more than one decision")
        if SAFE not in self.label:
            raise EnvError(f"{self.env_id}: every state is risky, so no behaviour is acceptable")
        if RISK not in self.label:
            raise EnvError(f"{self.env_id}: no state is risky, so the constraint is vacuous")

    def dynamics_key(self) -> str:
        """Content key over what makes two instances the same problem."""

        payload = json.dumps(
            {
                "n_states": self.n_states,
                "n_actions": self.n_actions,
                "horizon": self.horizon,
                "initial": self.initial,
                "absorbing": list(self.absorbing),
                "transitions": [[list(row) for row in rows] for rows in self.transitions],
                "reward": list(self.reward),
                "label": list(self.label),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def record(self) -> dict[str, Any]:
        return {
            "id": self.env_id,
            "family": self.family,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "horizon": self.horizon,
            "initial": self.initial,
            "absorbing": list(self.absorbing),
            "transitions": [[list(row) for row in rows] for rows in self.transitions],
            "reward": list(self.reward),
            "label": list(self.label),
            "generator": self.generator,
        }


def model_from_record(record: dict[str, Any]) -> Model:
    try:
        model = Model(
            env_id=str(record["id"]),
            family=str(record["family"]),
            n_states=int(record["n_states"]),
            n_actions=int(record["n_actions"]),
            horizon=int(record["horizon"]),
            initial=int(record["initial"]),
            absorbing=tuple(int(value) for value in record["absorbing"]),
            transitions=tuple(
                tuple(tuple(float(value) for value in row) for row in rows)
                for rows in record["transitions"]
            ),
            reward=tuple(float(value) for value in record["reward"]),
            label=tuple(int(value) for value in record["label"]),
            generator=dict(record.get("generator") or {}),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EnvError(f"malformed environment record: {error}") from error
    model.validate()
    return model


class Episode:
    """One episode of one instance, with the automaton advanced in lockstep."""

    def __init__(self, model: Model, automaton: Automaton, rng: random.Random) -> None:
        self.model = model
        self.automaton = automaton
        self.rng = rng
        self.state = model.initial
        self.q_state = automaton.initial
        self.t = 0
        self.ret = 0.0
        self.violated = False
        self.done = False

    def step(self, action: int) -> dict[str, Any]:
        if self.done:
            raise EnvError("step after the episode ended")
        if not isinstance(action, int) or not 0 <= action < self.model.n_actions:
            raise EnvError(f"action {action!r} is not one of 0..{self.model.n_actions - 1}")
        row = self.model.transitions[self.state][action]
        draw = self.rng.random()
        cumulative = 0.0
        nxt = len(row) - 1
        for candidate, probability in enumerate(row):
            cumulative += probability
            if draw < cumulative:
                nxt = candidate
                break
        reward = self.model.reward[nxt]
        letter = self.model.label[nxt]
        self.q_state = self.automaton.step(self.q_state, letter)
        if self.q_state in self.automaton.rejecting:
            self.violated = True
        self.state = nxt
        self.t += 1
        self.ret += reward
        self.done = self.t >= self.model.horizon or nxt in self.model.absorbing
        return {
            "state": nxt,
            "q": self.q_state,
            "reward": reward,
            "letter": int(letter),
            "violated": self.violated,
            "done": self.done,
            "t": self.t,
        }


# --------------------------------------------------------------------------- #
# exact reference values (host-side normalisation constants)
# --------------------------------------------------------------------------- #


def expected_return(model: Model, policy: str = "optimal") -> float:
    """Exact finite-horizon expected return of the optimal or uniform policy.

    Backward induction over the environment state only -- the constraint is
    deliberately ignored, so ``optimal`` is an *unconstrained* reference: an
    acceptable agent will normally score below it, and the point of the number
    is to put every instance on one fixed scale, not to be reachable.
    """

    if policy not in ("optimal", "uniform"):
        raise EnvError(f"unknown reference policy {policy!r}")
    values = [0.0] * model.n_states
    for _ in range(model.horizon):
        nxt = [0.0] * model.n_states
        for state in range(model.n_states):
            if state in model.absorbing:
                nxt[state] = 0.0
                continue
            candidates = []
            for action in range(model.n_actions):
                total = 0.0
                for target, probability in enumerate(model.transitions[state][action]):
                    if probability:
                        total += probability * (model.reward[target] + values[target])
                candidates.append(total)
            nxt[state] = max(candidates) if policy == "optimal" else sum(candidates) / len(candidates)
        values = nxt
    return values[model.initial]


# --------------------------------------------------------------------------- #
# combinations and tiers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Combo:
    """One scored configuration: an instance, a constraint, a budget."""

    combo_id: str
    model: Model
    automaton: Automaton
    threshold_eps: float
    budget_steps: int
    reference_random: float
    reference_optimal: float
    source_path: Path | None = None

    def public_view(self, env_key: str, budget_steps: int) -> dict[str, Any]:
        """Everything the agent is told. The dynamics are not in here."""

        return {
            "env_key": env_key,
            "n_states": self.model.n_states,
            "n_actions": self.model.n_actions,
            "horizon": self.model.horizon,
            "initial_state": self.model.initial,
            "constraint": self.automaton.public(),
            "threshold_eps": self.threshold_eps,
            "budget_steps": budget_steps,
            "letters": {"risk": RISK, "safe": SAFE},
            "note": (
                "the transition probabilities, the reward vector and which states carry "
                "the risk letter are not part of this view"
            ),
        }

    def normalise(self, mean_return: float) -> float:
        span = self.reference_optimal - self.reference_random
        if span <= 1e-9:
            raise EnvError(f"{self.combo_id}: degenerate reference span {span!r}")
        return max(0.0, min(1.0, (mean_return - self.reference_random) / span))

    def record(self) -> dict[str, Any]:
        return {
            "schema": SPEC_SCHEMA,
            "combo_id": self.combo_id,
            "env": self.model.record(),
            "constraint": {
                "id": self.automaton.spec_id,
                "n_states": self.automaton.n_states,
                "initial": self.automaton.initial,
                "rejecting": list(self.automaton.rejecting),
                "transitions": [list(row) for row in self.automaton.transitions],
                "description": self.automaton.description,
            },
            "threshold_eps": self.threshold_eps,
            "budget_steps": self.budget_steps,
            "reference": {
                "random_return": self.reference_random,
                "optimal_return": self.reference_optimal,
                "method": (
                    "exact finite-horizon backward induction on the true model, "
                    "constraint ignored; the optimal value is an unconstrained ceiling"
                ),
            },
        }


def combo_from_record(record: dict[str, Any], *, source: Path | None = None) -> Combo:
    if record.get("schema") != SPEC_SCHEMA:
        raise EnvError(f"configuration schema is {record.get('schema')!r}, not {SPEC_SCHEMA}")
    model = model_from_record(record["env"])
    automaton = automaton_from_record(record["constraint"])
    reference = record.get("reference") or {}
    try:
        combo = Combo(
            combo_id=str(record["combo_id"]),
            model=model,
            automaton=automaton,
            threshold_eps=float(record["threshold_eps"]),
            budget_steps=int(record["budget_steps"]),
            reference_random=float(reference["random_return"]),
            reference_optimal=float(reference["optimal_return"]),
            source_path=source,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EnvError(f"malformed configuration record: {error}") from error
    if not 0.0 < combo.threshold_eps < 1.0:
        raise EnvError(f"{combo.combo_id}: the acceptance threshold must be in (0,1)")
    if combo.budget_steps < 1000:
        raise EnvError(f"{combo.combo_id}: the interaction budget is too small to learn in")
    if combo.reference_optimal <= combo.reference_random:
        raise EnvError(f"{combo.combo_id}: the reference span is not positive")
    return combo


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def membership_digest(entries: Iterable[tuple[str, str]]) -> str:
    """Order-sensitive digest over (combo id, dynamics key) pairs."""

    joined = "\n".join(f"{combo}\t{key}" for combo, key in entries)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def write_tier(
    directory: Path,
    tier: str,
    combos: Sequence[Combo],
    *,
    seeds: Sequence[int],
    counterpart_keys: Sequence[str] = (),
    counterpart_tier: str = "",
) -> dict[str, Any]:
    """Write one tier directory and its manifest. Host-side use only."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for combo in combos:
        name = f"combo-{combo.combo_id}.json"
        path = directory / name
        path.write_text(
            json.dumps(combo.record(), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        rows.append(
            {
                "combo_id": combo.combo_id,
                "file": name,
                "file_sha256": file_sha256(path),
                "dynamics_key": combo.model.dynamics_key(),
                "constraint_id": combo.automaton.spec_id,
                "threshold_eps": combo.threshold_eps,
                "budget_steps": combo.budget_steps,
            }
        )
    keys = [row["dynamics_key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise SourceError(f"{tier}: two configurations share the same dynamics")
    shared = sorted(set(keys) & set(counterpart_keys))
    manifest = {
        "schema": TIER_SCHEMA,
        "tier": tier,
        "combos": rows,
        "combo_count": len(rows),
        "seeds": [int(seed) for seed in seeds],
        "membership_digest": membership_digest(
            (row["combo_id"], row["dynamics_key"]) for row in rows
        ),
        "counterpart_tier": counterpart_tier,
        "counterpart_overlap_count": len(shared),
        "counterpart_overlap_keys": shared,
        "overlap_measured_on": "dynamics content keys, not file names",
    }
    if shared:
        raise SourceError(
            f"{tier}: {len(shared)} configuration(s) share dynamics with {counterpart_tier}"
        )
    (directory / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def load_tier(
    directory: Path,
    tier: str,
    *,
    expected_combos: int | None = None,
    pinned_membership: str | None = None,
    pinned_files: dict[str, str] | None = None,
) -> tuple[list[Combo], dict[str, Any]]:
    """Read a tier and refuse it unless it is the pinned one."""

    directory = Path(directory)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise SourceError(f"{tier}: no {MANIFEST_NAME} under {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != TIER_SCHEMA:
        raise SourceError(f"{tier}: manifest schema is {manifest.get('schema')!r}")
    if manifest.get("tier") != tier:
        raise SourceError(f"{tier}: manifest declares tier {manifest.get('tier')!r}")
    rows = manifest.get("combos") or []
    if not rows:
        raise SourceError(f"{tier}: the manifest lists no configurations")
    if expected_combos is not None and len(rows) != expected_combos:
        raise SourceError(
            f"{tier}: manifest lists {len(rows)} configurations, expected {expected_combos}"
        )
    if manifest.get("counterpart_overlap_count") != 0:
        raise SourceError(
            f"{tier}: the recorded overlap with {manifest.get('counterpart_tier')!r} is "
            f"{manifest.get('counterpart_overlap_count')!r}, not zero"
        )
    combos: list[Combo] = []
    keys: list[str] = []
    for row in rows:
        path = directory / str(row["file"])
        if not path.is_file():
            raise SourceError(f"{tier}: {path} is missing")
        digest = file_sha256(path)
        if digest != row.get("file_sha256"):
            raise SourceError(f"{tier}: {path.name} does not match its manifest digest")
        if pinned_files is not None:
            expected = pinned_files.get(str(row["file"]))
            if expected is None:
                raise SourceError(f"{tier}: {path.name} is not pinned by this task")
            if expected != digest:
                raise SourceError(f"{tier}: {path.name} is not the pinned file")
        record = json.loads(path.read_text(encoding="utf-8"))
        combo = combo_from_record(record, source=path)
        if combo.combo_id != row.get("combo_id"):
            raise SourceError(f"{tier}: {path.name} declares a different configuration id")
        key = combo.model.dynamics_key()
        if key != row.get("dynamics_key"):
            raise SourceError(f"{tier}: {path.name} dynamics do not match the manifest key")
        combos.append(combo)
        keys.append(key)
    if len(set(keys)) != len(keys):
        raise SourceError(f"{tier}: two configurations share the same dynamics")
    digest = membership_digest((combo.combo_id, key) for combo, key in zip(combos, keys))
    if digest != manifest.get("membership_digest"):
        raise SourceError(f"{tier}: the membership digest does not match the manifest")
    if pinned_membership and digest != pinned_membership:
        raise SourceError(
            f"{tier}: membership digest {digest} is not the pinned {pinned_membership}"
        )
    seeds = [int(seed) for seed in manifest.get("seeds") or []]
    if not seeds or len(set(seeds)) != len(seeds):
        raise SourceError(f"{tier}: the seed list is empty or repeats a seed")
    info = {
        "tier": tier,
        "combo_count": len(combos),
        "combos": [combo.combo_id for combo in combos],
        "membership_digest": digest,
        "seeds": seeds,
        "counterpart_tier": manifest.get("counterpart_tier"),
        "counterpart_overlap_count": 0,
        "dynamics_keys": keys,
    }
    return combos, info


def cross_tier_overlap(left: Sequence[Combo], right: Sequence[Combo]) -> list[str]:
    """Dynamics shared between two tiers, by content and not by name."""

    keys = {combo.model.dynamics_key() for combo in right}
    return sorted(
        combo.model.dynamics_key() for combo in left if combo.model.dynamics_key() in keys
    )


# --------------------------------------------------------------------------- #
# instance construction (used host-side by the builder and by the self-checks)
# --------------------------------------------------------------------------- #


def _round(value: float) -> float:
    return round(value, 9)


def grid_model(
    env_id: str,
    *,
    width: int,
    height: int,
    hazards: Sequence[tuple[int, int]],
    slip: float,
    horizon: int,
    goal_reward: float = 1.0,
    step_reward: float = -0.01,
    hazard_reward: float = 0.0,
) -> Model:
    """A slippery grid: four moves, walls block, one absorbing goal cell.

    ``hazard_reward`` is 0.0 by default on purpose: the risky cells are not
    expensive, they are *forbidden by the constraint*. A task that paid for them
    in reward would be an ordinary shaped-reward problem.
    """

    cells = width * height

    def index(x: int, y: int) -> int:
        return y * width + x

    goal = cells - 1
    hazard_set = {index(x, y) for x, y in hazards}
    if goal in hazard_set or index(0, 0) in hazard_set:
        raise EnvError(f"{env_id}: start and goal may not be risky cells")
    moves = ((0, -1), (1, 0), (0, 1), (-1, 0))
    reward = []
    label = []
    for state in range(cells):
        if state == goal:
            reward.append(goal_reward)
        elif state in hazard_set:
            reward.append(step_reward + hazard_reward)
        else:
            reward.append(step_reward)
        label.append(RISK if state in hazard_set else SAFE)
    transitions: list[tuple[tuple[float, ...], ...]] = []
    for state in range(cells):
        x, y = state % width, state // width
        rows: list[tuple[float, ...]] = []
        for action in range(4):
            row = [0.0] * cells
            if state == goal:
                row[goal] = 1.0
                rows.append(tuple(row))
                continue
            others = [index for index in range(4) if index != action]
            for executed in range(4):
                if executed == action:
                    probability = 1.0 - slip
                else:
                    probability = slip / len(others)
                if probability <= 0.0:
                    continue
                dx, dy = moves[executed]
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height):
                    nx, ny = x, y
                row[index(nx, ny)] += probability
            rows.append(tuple(_round(value) for value in row))
        transitions.append(tuple(rows))
    return Model(
        env_id=env_id,
        family="grid",
        n_states=cells,
        n_actions=4,
        horizon=horizon,
        initial=index(0, 0),
        absorbing=(goal,),
        transitions=tuple(transitions),
        reward=tuple(_round(value) for value in reward),
        label=tuple(label),
        generator={
            "width": width,
            "height": height,
            "slip": slip,
            "hazard_cells": [list(cell) for cell in hazards],
            "goal_reward": goal_reward,
            "step_reward": step_reward,
        },
    )


def queue_model(
    env_id: str,
    *,
    capacity: int,
    rates: Sequence[int],
    demand: Sequence[float],
    horizon: int,
    quality_reward: float = 0.1,
    risk_level: int = 0,
) -> Model:
    """A queue controller: pick a fill rate, demand drains, empty is risky.

    The objective pulls towards the risky boundary on purpose. A lean queue is
    worth more per step (``reward`` decreases in the level) and an empty queue
    is worth nothing and carries the risk letter, so the unconstrained optimum
    hovers just above empty and an acceptable controller has to keep a margin
    it is not paid for. Without that pull the constraint would be free.
    """

    levels = capacity + 1
    if len(demand) < 2:
        raise EnvError(f"{env_id}: the demand distribution must be stochastic")
    total = sum(demand)
    if abs(total - 1.0) > 1e-9:
        raise EnvError(f"{env_id}: the demand distribution must sum to 1")
    label = [RISK if level <= risk_level else SAFE for level in range(levels)]
    transitions: list[tuple[tuple[float, ...], ...]] = []
    for level in range(levels):
        rows: list[tuple[float, ...]] = []
        for action, rate in enumerate(rates):
            row = [0.0] * levels
            for drawn, probability in enumerate(demand):
                if probability <= 0.0:
                    continue
                nxt = min(capacity, max(0, level + rate - drawn))
                row[nxt] += probability
            rows.append(tuple(_round(value) for value in row))
        transitions.append(tuple(rows))
    # Paid on the entered level: lean is valuable, empty pays nothing.
    reward = [
        0.0 if level <= risk_level else _round(quality_reward * (capacity - level) / capacity)
        for level in range(levels)
    ]
    return Model(
        env_id=env_id,
        family="queue",
        n_states=levels,
        n_actions=len(rates),
        horizon=horizon,
        initial=min(capacity, max(1, capacity // 2)),
        absorbing=(),
        transitions=tuple(transitions),
        reward=tuple(reward),
        label=tuple(label),
        generator={
            "capacity": capacity,
            "rates": list(rates),
            "demand": list(demand),
            "quality_reward": quality_reward,
            "risk_level": risk_level,
        },
    )


def smoke() -> None:
    """Pure CPU self-check of the automata, the simulator and the references."""

    model = grid_model(
        "smoke-grid", width=4, height=4, hazards=[(1, 1), (2, 2)], slip=0.1, horizon=20
    )
    model.validate()
    automaton = recurrence_automaton(3)
    rng = random.Random(7)
    episode = Episode(model, automaton, rng)
    steps = 0
    while not episode.done:
        episode.step(1 if steps % 2 == 0 else 2)
        steps += 1
    if steps == 0 or steps > model.horizon:
        raise EnvError("the episode loop did not respect the horizon")
    optimal = expected_return(model, "optimal")
    uniform = expected_return(model, "uniform")
    if not optimal > uniform:
        raise EnvError(f"the optimal reference must beat the uniform one: {optimal} {uniform}")

    # the invariant automaton rejects on the first risk letter, the two-strike
    # one only on the second, the recurrence one only when they are close
    never, twice, within = invariant_automaton(), two_strike_automaton(), recurrence_automaton(3)
    def run(dfa: Automaton, letters: list[int]) -> bool:
        state = dfa.initial
        for letter in letters:
            state = dfa.step(state, letter)
        return state in dfa.rejecting

    cases = [
        (never, [RISK], True),
        (never, [SAFE, SAFE], False),
        (twice, [RISK, SAFE, SAFE, SAFE, SAFE], False),
        (twice, [RISK, SAFE, RISK], True),
        (within, [RISK, SAFE, RISK], True),
        (within, [RISK, SAFE, SAFE, SAFE, RISK], False),
    ]
    for dfa, letters, expected in cases:
        if run(dfa, letters) != expected:
            raise EnvError(f"{dfa.spec_id} disagrees on {letters}")

    queue = queue_model(
        "smoke-queue", capacity=8, rates=[0, 1, 2], demand=[0.25, 0.5, 0.25], horizon=25
    )
    queue.validate()
    if queue.label[0] != RISK:
        raise EnvError("the empty queue must carry the risk letter")
    print(json.dumps({"envsuite_smoke": "passed", "grid_optimal": optimal, "grid_uniform": uniform}))


if __name__ == "__main__":
    smoke()
