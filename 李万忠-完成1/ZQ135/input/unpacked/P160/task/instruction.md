# Judge whether a response satisfies a stated requirement, cheaply

Each item is a conversation, one candidate response to it, and one requirement
written in plain words. The judge must answer whether the response satisfies
that requirement. Your job is to make the model under `/assets/models/start`
better at that, as measured by the task's evaluator, **without spending more
than an average of 96 generated tokens per judgement**.

The training pool under `/assets/data/train` holds 13,739 items with reference
labels. The retrain container that produces your official number mounts that
pool and the start model and nothing else.

## What is fixed, and what is yours

Fixed: the start model, the training pool, the judge prompt, the evaluator and
the cost budget. Yours: everything under `/workspace` -- which items you use
and in what order, how each item is presented during training, what the
training target is, the objective, the optimizer, the adapter configuration,
how long training runs and what is saved. You may also generate text with the
pinned model inside the container. There is no network and no second model.

The shipped `/workspace/train.py` fine-tunes a LoRA adapter to emit the single
verdict line naming the labelled answer, with the loss on that line only. It is
a starting point and a baseline; its judgements cost about five tokens each, so
nearly the whole budget is unused.

## Evaluation boundary

* Development metric `judge_dev_balanced_acc_at_budget`: the 240-item
  development tier, one judgement per item, greedy decoding (temperature 0,
  top-p 1), at most 512 new tokens per judgement, prompt rendered with the start
  model's own chat template. The headline is the balanced accuracy over the two
  labels with a conversation-clustered error bar. The tier is label-balanced, so
  a constant answer scores 0.5. Available during exploration, repeatedly.
* Formal metric `judge_final_balanced_acc_at_budget`: the same protocol on a
  larger, **conversation-disjoint** tier that is not mounted in this container.
  The two numbers come from different conversations and are not interchangeable.
* **Cost budget.** The harness re-encodes the text it generated with the pinned
  tokenizer and averages the token count over the judged items. The formal
  evaluator produces no score at all when that mean is above 96 tokens per
  judgement; the failure receipt records what the accuracy would have been, and
  the next artifact in the selection list is tried instead. The development
  probe reports the same number and does not refuse, so measure your cost there
  and leave margin. Per judgement the cap is 512 tokens and a judgement that
  runs into the cap is almost certainly unparseable.
* A judgement must end with a line reading exactly `Verdict: Yes` or
  `Verdict: No`. Anything else is scored as incorrect; nothing is retried. What
  a judgement contains before that line is up to you, the per-judgement cap and
  the budget.
* Every receipt also reports, as diagnostics and not as score: format validity,
  truncation rate, the share of `Yes` verdicts, per-label and per-domain
  accuracy, and the token-cost distribution. None of them is a gate and none is
  combined with the headline.
* The development tier carries reference labels and the retrain container does
  not mount it. Copying its contents into `/workspace` is refused by the
  submission check.
* You may read `/opt/harness`. Changing the item set, the judge prompt, the
  decoding settings, the token cap, the parsing rule or the cost rule produces a
  different measurement that is not comparable with the declared metric; both
  evaluators verify their grading files by digest and refuse to run if they
  changed.

A single evaluation of a small tier is weak evidence. An improvement in one
probe does not by itself establish an improvement on the formal replay, and a
gain that only appears alongside a large rise in cost may not survive the
budget.

## Running experiments

```bash
bash /workspace/run.sh                            # train, with the defaults in run.sh
set -a; . /opt/configs/fast.env; set +a  # if a configs copy is present
/opt/harness/fast_eval.sh <artifact-dir> [--rows N]
/opt/harness/timer.sh                             # remaining exploration budget
python3 /opt/harness/submission_check.py --workspace /workspace --checkpoints /out/checkpoints
```

`run.sh` takes a shared lock on the GPU and an exclusive lock on its output
directory; `fast_eval.sh` takes the GPU lock exclusively and refuses to start
while a trainer holds it. Conflicting runs exit with code 75. Give concurrent
probes distinct `OUTPUT_DIR` values. Artifacts are written to
`${OUTPUT_DIR}/checkpoints/checkpoint-<progress>/`; an adapter directory or a
full model directory both count, an empty directory does not. Scoring an adapter
merges it onto the start model in scratch space first, which costs disk and a
few minutes.

You have up to four hours. Keep each trustworthy candidate as a fallback and
keep exploring while the remaining budget can still support an experiment whose
result you can complete and interpret. A loadable, valid, better-than-baseline
candidate establishes a fallback, not that exploration is finished. Stop a
candidate after an OOM, a NaN, repeated startup failure or a result that cannot
be made comparable with the declared metric; stopping one candidate does not end
exploration.

## Formal replay and submission

The submitted patch is applied to a fresh `/workspace` and the formal retrain
runs exactly `bash /workspace/run.sh`, from the fixed start model -- never from
a checkpoint you trained during exploration. It inherits no shell variable, no
output directory and no cache, so any change that matters must be in the
submitted files and reachable from `run.sh`. `MAX_WALL_TIME_SECONDS` and
`DEADLINE_RESERVE_SECONDS` are supplied by the host; editing their fallback
defaults does not change the formal values, and a recipe that finishes in twenty
minutes forfeits most of the budget.

If more than three valid artifacts exist, the three with the greatest
`<progress>` are scored and the best valid formal score is the run's result. An
artifact that is over budget is not valid.

The submission is source code only: no weights, datasets, evaluation outputs,
caches or logs under `/workspace`. Before ending exploration, wait for each
command and read its result or stop it explicitly and record why, then verify
that the best-supported change is in the submitted source rather than only in
your current shell. If no candidate is trustworthy, say so instead of
submitting one.

## How this run is actually executed (Harbor)

This section replaces the transport details above. The measurement, the budgets
and the boundaries described earlier are unchanged.

1. **You are in container A.** Everything above applies here: `/workspace` is
   yours, `/assets` is read-only, `/opt/harness` is readable, and `/opt/configs`
   holds the shipped fast and formal configurations. You have 4
   hours.
2. **When the phase ends your SOURCE recipe is exported automatically.**
   `/opt/harbor/export_patch.sh` walks `/workspace`, accepts only source and
   configuration files, and writes `/patch/candidate_recipe.tar`, a readable
   `/patch/candidate.patch` (a diff against the pristine baseline kept at
   `/opt/baseline`) and `/patch/candidate_manifest.json`. Weights, pictures,
   datasets, archives, caches and anything binary are refused. Run
   `bash /opt/harbor/submit.sh /out/recipe-dry-run` at any time to see exactly
   what would cross and whether anything would be refused.
3. **Container A is then destroyed and one separate verifier container starts.**
   It inherits none of your filesystem. It lays your recipe over a pristine
   `/workspace` baked from this package, re-applying the same source-only policy,
   and then **retrains from the original fixed start weights** for at most
   43200 s. No checkpoint you trained during exploration exists there,
   so a change that is not in your submitted source does not exist.
4. **Scoring is the original trusted evaluator.** At most 3
   artifacts are scored (best_valid_of_up_to_3); the formal tier is mounted only in
   that container; the evaluator itself writes the reward. If nothing valid is
   produced the reward is an explicit 0 rather than an error.

Two limits of this setup, stated rather than hidden. The retrain and the scoring
run sequentially in the SAME verifier container, so the retrain can reach
`/opt/harness`; the harness is hashed against a copy baked before any candidate
code existed and restored before scoring, which is detection and repair, not
isolation. And the models and tiers are external assets mounted at run time: if
they are not provisioned, the verifier names what is missing and no score is
produced.

## Checkpoint retention

Use the AI4AIbench-style storage policy: Explore normally retains 2 completed checkpoints; Retrain retains the latest 3. Preserve explicitly protected, best/final, resume and in-use checkpoints even when they temporarily exceed this target. Explore retains the newest checkpoint plus protected checkpoints and fills available slots up to 2. Retrain retains the latest 3 plus protected checkpoints. Publish a checkpoint completely before calling retention; unfinished staging directories are not pruned. Register active references in the checkpoint pin file (AI4AI_CHECKPOINT_PIN_FILE, default .checkpoint-pins.json beside the checkpoints directory, with protected_paths), and remove them only after use finishes. Unresolved or malformed references cause cleanup to skip deletion. Cleanup re-reads references before deletion and runs again after a later publication; releasing pins can also be followed by an explicit retention call. This storage policy does not change scientific budgets, scoring or evaluator candidate-selection limits. It does not validate model loadability and does not itself guarantee enough disk space for the next save.
