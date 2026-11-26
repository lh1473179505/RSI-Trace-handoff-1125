# Compressed encoder artifact: fixed contract

## Objective

Start from the fixed QNLI-fine-tuned BERT-base checkpoint in
`/assets/public/base_model`, and produce a structured-pruned copy that keeps the
same architecture and tensor names but removes **70% of its per-token FLOPs**
according to the accounting below.  The copy is scored by held-out QNLI
accuracy: higher is better.

The task is retraining-free in the sense that only the fixed checkpoint and the
100K-token fixed calibration pool may be used.  There is no access to the
original training pipeline, to additional unlabeled corpora, or to external
weights.  Any selection, search, activation analysis, or weight adjustment that
uses only those inputs is allowed.

## Structured units

A unit is an attention head or a feed-forward neuron.

* Head `(l, h)` owns rows `[h*64:(h+1)*64]` of `query`, `key` and `value`
  weight/bias in layer `l`, plus columns `[h*64:(h+1)*64]` of
  `attention.output.dense.weight`.
* Neuron `(l, j)` owns row `j` of `intermediate.dense.weight`, entry `j` of
  `intermediate.dense.bias`, and column `j` of `output.dense.weight`.

A unit counts as removed only when **all** of its entries are exactly zero.
A unit with a non-trivial number of nonzero entries is retained and contributes
nothing to the measured compression.  Partially zeroed units are rejected by the
trusted checker (`prunelib/spec.py` mirrors the same rule locally).

FLOPs weights per token are fixed:

```
one head   : 4 * 768 * 64  = 196608
one neuron : 2 * 768       = 1536
total      : 12*12*196608 + 12*3072*1536 = 84934656
```

The retained fraction must be inside `[0.299, 0.301]`, i.e. measured compression
inside `[0.699, 0.701]`.

## Artifact format

A candidate is a real directory containing at least:

* `config.json` - parsed-equal to the fixed checkpoint's config;
* `model.safetensors` - float32 tensors with exactly the checkpoint's key set and
  shapes.

Extra diagnostic files are ignored by the scorer.  Do not rely on pickle files or
on candidate code being imported by the scorer: the scorer builds the model from
the fixed config/tokenizer and strict-loads only these tensors.

## Development signal

`/assets/dev/qnli_dev_a.jsonl` is a fixed half of the official QNLI validation
split.  Use `/opt/harness/fast_eval.py` to score a candidate directory:

```bash
python3 /opt/harness/fast_eval.py \
  --checkpoint /out/checkpoints/checkpoint-100 \
  --out /out/fast_eval.json
```

It reports accuracy on dev-A together with the measured structural compression.
The final score uses a disjoint half of the same official validation split and is
never visible during exploration.

## Outputs and retention

Write everything under `/out` (never inside `/workspace`).  Publish candidates
through the supplied retention helper at the real save site:

```python
from checkpoint_retention import CheckpointStore   # /opt/harness on sys.path
store = CheckpointStore("/out/checkpoints", keep=2)
with store.saving(progress=100, pins=("final",)) as tmp:
    export_artifact(state, config, tmp)
```

Retention is 1-2 checkpoints during exploration and 3 during clean
reconstruction.  Finish by writing `/out/candidates.json` as a JSON list of at
most three `{"progress": <int>, "path": "<relative directory>"}` records.  The
trusted scorer evaluates every listed candidate and keeps the best valid one
(maximize accuracy, ties broken by lower progress).

## Submission

Source changes under `/workspace` are the submission.  When the recipe is ready,
run `/opt/harness/submit.sh` as the final action.  It snapshots the editable
workspace against the fixed baseline and writes
`/workspace/submission/candidate.patch` plus `submission.json`.  If no usable
recipe is found, run `/opt/harness/no_candidate.sh` instead.

Do not hand-write the patch or the submission receipt.
