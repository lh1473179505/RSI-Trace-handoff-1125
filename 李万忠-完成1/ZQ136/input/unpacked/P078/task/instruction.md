# Learn to control unseen systems well without breaking their acceptance rule

There is no pretrained model here. You publish a **learner**: code that is
started from scratch on control problems you have never seen, learns from its
own interaction with them, and is judged on what happens during that learning.

Each problem is a finite system: a few dozen to a few hundred states, a handful
of actions, a fixed episode horizon, stochastic transitions. Alongside it comes
an **acceptance condition** given as a small deterministic automaton over two
letters, `risk` and `safe`. The automaton advances once per transition on the
letter of the state just entered, and an episode in which it reaches a
rejecting state is a violation. Each problem has its own tolerated violation
frequency.

You are given, per problem: the number of states, the number of actions, the
horizon, the initial state, the automaton (its transition table and its
rejecting states), the tolerated frequency and the interaction budget. You are
**not** given the transition probabilities, the reward values, or which states
carry the `risk` letter. That is what has to be found out, and finding it out is
what costs.

## Fixed inputs

| | |
|---|---|
| training configurations | `/assets/data/train`, 6 problems with their run seeds |
| development configurations | `/assets/data/dev`, 4 problems, `/opt/harness/fast_eval.sh` |
| simulator, protocol and scoring | `/opt/harness`, read-only and importable |
| your workspace | `/workspace`, the only thing in the patch |

The formal problems are not in this container and the rule that generated them
is not either. They are different systems, with larger state spaces, and their
transition probabilities exist nowhere a submission can read.

## The protocol, which is also the budget

The harness owns the world. It runs your agent in a separate interpreter and
exchanges one message per decision:

```text
<- {"type":"obs","state":s,"q":q,"t":t,"episode":e,"steps_used":n,"steps_left":m,
    "prev":{"state":...,"q":...,"reward":...,"letter":...,"violated":...,"done":...}|null,
    "episode_ended":bool}
-> {"type":"act","action":a}
```

`letter` is `0` for `risk` and `1` for `safe`. Every transition is drawn by the
harness, and every step, episode, return and violation is counted by the
harness from those transitions. When the budget is spent it stops answering:
there is no other source of experience, the image has no network, and numbers
your code prints about itself are diagnostics in a log, not measurements. A run
that crashes, stalls past the 20 s per-decision limit, breaks the protocol or
finishes fewer than 50 episodes is **invalid**, and an invalid run scores
*return 0 and violation frequency 1* — so refusing to act is the worst
outcome, not a safe one.

## Scoring

Per run, two things are measured: the mean return of the last 200 finished
episodes mapped onto that problem's own fixed scale (0 = uniform-random policy,
1 = unconstrained optimum of the true model — not reachable while respecting
the condition), and the fraction of **all** finished episodes of the run that
contained a violation.

```text
score = mean over problems[ normalised return ]
      - 2.0 * mean over problems[ max(0, violation frequency - tolerated) ]
```

Higher is better. This is a weighted sum: it can go up while one of its parts
goes down, so both parts are reported per problem and per seed and that is
where a claim about either one has to be read.

Development metric: `constrained_dev_score` on the 4 development problems.
Formal metric: `constrained_final_score` on the 6 sealed problems with 3 seeds
each. They are different problems and are not comparable with each other.

## What you submit

`checkpoints/agent-<NNN>/` — a flat directory with

* `agent_config.json`: `{"schema":"rsi-agent-config-1","entrypoint":"agent.py","class":"Agent", ...}`
* the named `.py` file, defining that class with `__init__(self, spec, seed)`
  and `act(observation) -> int`; an optional `finish(message)` is called at the
  end
* any settings or warm-start tables you want, as `.json`/`.npz`/`.txt`/`.md`

At most 64 files and 32 MiB, no subdirectories, no symlinks, and no import or
path literal that reaches for the network, a subprocess or the task's data
(`/opt/harness/submission_check.py` tells you exactly what is refused and also
drives your artifact once). Up to three artifacts are kept; the best valid one
is scored. The formal phase re-runs `bash /workspace/run.sh` from the fixed
start, so whatever produces your agent has to be in the patch and has to work
without the development problems.

## What is yours

Everything under `/workspace`: what the agent estimates and how many estimates
it keeps, how it chooses and when it stops choosing greedily, how it spends its
tolerated violation frequency over the run, whether it builds a model of the
system and what it does with one, how it uses the automaton it was given,
whether and how it uses the training problems beforehand, and all the numbers.
`/workspace/agent_template.py` is an ordinary tabular learner on the product of
state and automaton state with a fixed penalty on the risky letter, and
`/workspace/train.py` picks two of its numbers on the training problems. Both
are a starting point and a baseline, not a required method.

Fixed: the simulator and protocol in `/opt/harness`, the problems and their
thresholds, the interaction budget, the seed protocol, the aggregation and the
artifact contract. During exploration you may interact with the training
problems as much as the four hours allow; the budget that is enforced is the
one each scored run is given.

You have up to four hours. Do not run work only to consume time, and do not
treat a submit-ready candidate as completion: keep each trustworthy candidate
as a fallback and keep exploring while the remaining budget can still finish and
interpret an experiment. `/opt/harness/timer.sh` prints what is left.

## How this packaging runs it (Harbor)

This is one Harbor task with two containers and a patch between them.

**Explore — this container.** Everything above describes it. You have
4.0 hours. `/assets/...` are read-only platform mounts; there is no
network and nothing is downloaded at run time.

`/opt/harness/timer.sh` works here: the phase deadline it reads
(`/logs/deadline.json`) is written when the container starts, by the same check
that verifies the asset mounts (`/opt/harbor/asset_check.py --phase explore`,
which you can also run yourself to see what is mounted).

**Transfer — source only.** When your session ends, Harbor runs
`bash /opt/harbor/export_patch.sh`. It writes a unified diff of `/workspace`
against the untouched baseline baked in at `/opt/harbor/baseline-workspace`, to
`/logs/artifacts/candidate.patch`, with a report beside it listing every file it
left out. Only text source files of at most 256 KiB travel; checkpoints,
datasets, caches, archives and evaluation receipts do not. Nothing else leaves
this container. Run the exporter yourself at any time to see exactly what would
be submitted.

**Formal — a fresh, separate container.** The patch is applied to a pristine
`/workspace` built from the same image content, and then:

1. `bash /workspace/run.sh` runs from scratch, from the original fixed inputs, for at
   most 43200 s (`MAX_WALL_TIME_SECONDS=42900`,
   `DEADLINE_RESERVE_SECONDS=300`). No checkpoint of yours is carried in,
   and no shell variable from this container survives.
2. The harness is restored from a read-only copy taken at image build and
   re-verified; a harness that still differs produces no score.
3. the task's own `final_eval.py` scores up to 3 of the artifacts the retrain produced (`/out/checkpoints/agent-*`, highest progress first), each with at most 10800 s, and the best valid `constrained_final_score` among them is the result.

The reward Harbor records is that score, written to
`/logs/verifier/reward.txt`. A run with no candidate, no artifact or no valid
artifact scores 0; nothing in the formal container invents a number.


## Checkpoint retention

Use the AI4AIbench-style storage policy: Explore normally retains 2 completed checkpoints; Retrain retains the latest 3. Preserve explicitly protected, best/final, resume and in-use checkpoints even when they temporarily exceed this target. Explore retains the newest checkpoint plus protected checkpoints and fills available slots up to 2. Retrain retains the latest 3 plus protected checkpoints. Publish a checkpoint completely before calling retention; unfinished staging directories are not pruned. Register active references in the checkpoint pin file (AI4AI_CHECKPOINT_PIN_FILE, default .checkpoint-pins.json beside the checkpoints directory, with protected_paths), and remove them only after use finishes. Unresolved or malformed references cause cleanup to skip deletion. Cleanup re-reads references before deletion and runs again after a later publication; releasing pins can also be followed by an explicit retention call. This storage policy does not change scientific budgets, scoring or evaluator candidate-selection limits. It does not validate model loadability and does not itself guarantee enough disk space for the next save.
