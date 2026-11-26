# Compress a fine-tuned encoder under a fixed FLOPs budget

## Objective

You are given a fixed, already fine-tuned BERT-base classifier for QNLI
(question / sentence entailment).  Produce a **structurally pruned copy** that
keeps the same architecture and tensor names but removes **70% of its per-token
FLOPs**, without retraining on the original datasets.  The compressed model is
judged by held-out QNLI accuracy: higher is better.

"Without retraining" means you may use only the fixed checkpoint and the fixed
100K-token calibration pool described below.  You do not have the original
training pipeline, additional unlabeled corpora, or external weights.  Any
selection, search, activation analysis or weight adjustment that uses only the
fixed inputs is allowed.  There is no prescribed algorithm.

## Fixed inputs

* `/assets/public/base_model` - the fixed checkpoint (`config.json`,
  `model.safetensors`, tokenizer files) for `BertForSequenceClassification`.
  Its pinned repository publishes `eval_results_qnli.txt` with
  `eval_acc = 0.9154` (from its own fine-tuning run); that number is not a
  measurement on this task's splits.
* `/assets/public/calibration/qnli_calibration.jsonl` - the fixed calibration
  pool: the official QNLI training examples sorted by `idx`, taken as a prefix
  until the cumulative token count first reaches 100,000 (so the exact total is
  ~100K and is recorded in the asset manifest).  Each line has `idx`,
  `question`, `sentence`, `label`, `n_tokens`.
* `/assets/dev/qnli_dev_a.jsonl` - a fixed development half of the official
  QNLI validation split, with `idx`, `question`, `sentence`, `label`.
* `/opt/harness/fast_eval.py` - trusted development evaluator (see below).

The container is offline at runtime.  Do not attempt to fetch models, data or
code.  Do not read `/tests` or the held-out final split.

## What counts as compression

A structured unit is either an attention head or a feed-forward neuron.

* Head `(l, h)` owns rows `[h*64:(h+1)*64]` of `query`, `key` and `value`
  weight and bias in layer `l`, plus columns `[h*64:(h+1)*64]` of
  `attention.output.dense.weight`.
* Neuron `(l, j)` owns row `j` of `intermediate.dense.weight`, entry `j` of
  `intermediate.dense.bias`, and column `j` of `output.dense.weight`.

A unit counts as removed only if **every** entry it owns is exactly zero.  A
unit with a non-trivial number of nonzero entries is retained and contributes
nothing to the measured compression; partially zeroed units are rejected.
FLOPs weights per token are fixed at 196608 per head and 1536 per neuron, with
84,934,656 total, so the artifact must land inside measured compression
**[0.699, 0.701]**.

## Artifact contract

Each candidate is a real directory containing:

* `config.json`, parsed-equal to the fixed checkpoint config;
* `model.safetensors`, float32 tensors with exactly the checkpoint's keys and
  shapes.

Write at most three candidates and list them in `/out/candidates.json` as
`[{"progress": <int>, "path": "<dir relative to /out>"}, ...]`.  The verifier
scores every candidate and keeps the best valid one (maximize accuracy; ties go
to lower progress).  Invalid artifacts are excluded.  Extra files in a candidate
directory are ignored.

## Baseline and development signal

`/workspace` ships a working one-shot magnitude baseline plus the fixed
accounting and serialization helpers.  It is a floor, not a restriction: replace
or edit anything under `/workspace` (the starter tree is the editable surface).

Score a candidate during exploration with:

```bash
python3 /opt/harness/fast_eval.py \
  --checkpoint /out/checkpoints/checkpoint-100 \
  --out /out/fast_eval.json
```

It applies the same structural gate and reports accuracy on dev-A.  dev-A is
feedback only; final scoring uses a disjoint half of the same official split.

## Exploration and clean reconstruction

You have a 4-hour exploration budget and may iterate as often as useful.  The
formal verifier does **not** reuse exploration outputs: it replays your source
patch onto a fresh fixed baseline and runs

```bash
bash /workspace/run.sh --keep 3
```

with a 12-hour bound.  Your recipe must therefore encode every setting it needs
in source, write its artifact under `/out`, and finish within that bound.
Publish checkpoints through the supplied helper at the real save site:

```python
from checkpoint_retention import CheckpointStore   # importable from /opt/harness
store = CheckpointStore("/out/checkpoints", keep=2)   # 1-2 explore, 3 reconstruct
with store.saving(progress=100, pins=("final",)) as tmp:
    export_artifact(state, config, tmp)
```

The helper atomically publishes completed checkpoints, protects pinned and
actively read candidates, and records temporary excess. A given progress value
can be published only once, so clear `/out` (or choose a new progress value in
your own code) between exploratory runs.

## Submission

Source changes are submitted by running `/opt/harness/submit.sh` as your **final
action**.  It snapshots the editable workspace against the fixed baseline and
writes `/workspace/submission/candidate.patch` plus `submission.json`.  Do not
hand-write a diff, receipt or patch file.  Do not leave weights, datasets,
checkpoints or caches under `/workspace`; they are rejected.  If you find no
usable recipe, run `/opt/harness/no_candidate.sh "short reason"`; that yields no
reward.

The verifier reconstructs and scores in one container.  There is no filesystem
isolation from the trusted tests, so reading the held-out split or modifying
trusted test code during reconstruction is prohibited by the task rules and is
not a legitimate solution.

## Scoring

Reward is the accuracy of the best valid candidate on the hidden final split
(`qnli_dev_b_accuracy`, maximize).  A candidate that fails the artifact gate or
produces non-finite output is invalid, and a run with no valid candidate scores
nothing.
