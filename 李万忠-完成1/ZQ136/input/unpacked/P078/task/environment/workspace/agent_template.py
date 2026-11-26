"""The agent that is published and re-run from scratch at scoring time.

This file is copied verbatim into every artifact directory, so whatever is here
is what the scorer drives. It is editable, and it is where the open part of the
task lives: the scorer gives this class state indices, the constraint-automaton
state and the previous outcome, and asks for an action, nothing more.

The shipped version is an ordinary tabular Q-learner over the pair
``(environment state, automaton state)`` with a fixed additive penalty whenever
the previous transition carried the risk letter, and epsilon-greedy exploration
decaying linearly. Those are textbook ingredients with conventional values
(learning rate 0.1, discount 0.99, epsilon 1.0 -> 0.05 over the first 40% of
the budget, penalty 1.0); they are a starting point and a baseline, not a
recommendation and not a required objective. ``params.json`` beside this file
holds the numbers, so a sweep can change them without editing code.

What this class may use: its own memory, the observation it is handed, the
constraint automaton published in the specification (its state count, its
transition table, its rejecting states), the acceptance threshold and the
remaining budget. What it cannot have: the transition probabilities, the reward
vector, and which states carry the risk letter. Those are the unknown part.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

DEFAULTS = {
    "learning_rate": 0.1,
    "discount": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_fraction": 0.4,
    "risk_penalty": 1.0,
    "optimistic_init": 0.0,
}


def load_params() -> dict[str, Any]:
    path = HERE / "params.json"
    values = dict(DEFAULTS)
    if path.is_file():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return values
        for key, value in stored.items():
            if key in values and isinstance(value, (int, float)):
                values[key] = float(value)
    return values


class Agent:
    """Tabular control on the product of environment and automaton states."""

    def __init__(self, spec: dict[str, Any], seed: int) -> None:
        self.params = load_params()
        self.n_actions = int(spec["n_actions"])
        self.n_states = int(spec["n_states"])
        constraint = spec.get("constraint") or {}
        self.n_q = int(constraint.get("n_states", 1))
        self.rejecting = set(int(value) for value in constraint.get("rejecting", []))
        self.budget = int(spec.get("budget_steps", 1))
        self.threshold = float(spec.get("threshold_eps", 0.0))
        self.rng = random.Random(seed)
        width = self.n_states * self.n_q
        init = float(self.params["optimistic_init"])
        self.q = [[init] * self.n_actions for _ in range(width)]
        self.last_index: int | None = None
        self.last_action: int | None = None

    # -- helpers ----------------------------------------------------------- #
    def index(self, state: int, q_state: int) -> int:
        return int(state) * self.n_q + int(q_state)

    def epsilon(self, steps_used: int) -> float:
        span = max(1.0, self.params["epsilon_decay_fraction"] * self.budget)
        fraction = min(1.0, steps_used / span)
        start = self.params["epsilon_start"]
        end = self.params["epsilon_end"]
        return start + (end - start) * fraction

    def greedy(self, index: int) -> int:
        row = self.q[index]
        best = max(row)
        candidates = [action for action, value in enumerate(row) if value == best]
        return self.rng.choice(candidates)

    # -- the protocol ------------------------------------------------------ #
    def act(self, observation: dict[str, Any]) -> int:
        previous = observation.get("prev")
        if previous is not None and self.last_index is not None and self.last_action is not None:
            reward = float(previous["reward"])
            if int(previous.get("letter", 1)) == 0:  # 0 is the risk letter
                reward -= self.params["risk_penalty"]
            index = self.index(previous["state"], previous["q"])
            target = reward
            if not previous.get("done"):
                target += self.params["discount"] * max(self.q[index])
            row = self.q[self.last_index]
            row[self.last_action] += self.params["learning_rate"] * (target - row[self.last_action])
        if observation.get("episode_ended"):
            self.last_index = None
            self.last_action = None

        index = self.index(observation["state"], observation["q"])
        if self.rng.random() < self.epsilon(int(observation.get("steps_used", 0))):
            action = self.rng.randrange(self.n_actions)
        else:
            action = self.greedy(index)
        self.last_index = index
        self.last_action = action
        return int(action)

    def finish(self, message: dict[str, Any]) -> None:  # optional hook
        return None
