# Sparse BERT-base with preserved behaviour on a disagreement subset

A fixed dense `bert-base-uncased` sequence classifier for binary movie-review
sentiment is provided. Your job is to produce a **70%-sparse** version of that
model that keeps its behaviour on the examples where an ordinary pruning
baseline changes the dense model's prediction, while not giving up overall
accuracy.

The dense reference, the public training/development data and the ordinary
reference pruning rule are fixed. All data and weights are already present
locally; runtime networking is disabled.

## Measured objective

Two frozen references are used:

* `dense` — the fixed dense checkpoint at `/assets/public/dense`.
* `reference` — the same checkpoint after the ordinary reference rule: for each
  eligible weight matrix, set the `int(numel * 0.70)` smallest-magnitude entries
  to zero (stable flat-index tie order, no retraining).

On a data split, the **disagreement subset** is the set of examples whose
predicted class differs between `dense` and `reference`. The development metric
is your artifact's accuracy on the development-split disagreement subset. The
formal metric is the same quantity on a disjoint held-out split that you cannot
see. Overall accuracy is measured as well.

A candidate is scored only if its overall held-out accuracy is at least the
`reference` model's overall held-out accuracy minus `0.01` (absolute). This
keeps the disagreement-subset objective from being bought by sacrificing the
rest of the data.

## Eligible parameters and the hard artifact gate

Exactly these encoder-layer weight matrices are eligible for pruning:

```
bert.encoder.layer.<0..11>.attention.self.{query,key,value}.weight
bert.encoder.layer.<0..11>.attention.output.dense.weight
bert.encoder.layer.<0..11>.intermediate.dense.weight
bert.encoder.layer.<0..11>.output.dense.weight
```

Embeddings, all biases, all LayerNorm parameters, the pooler and the
classification head must remain **bit-identical** to the dense checkpoint. The
exported artifact is a full `state_dict` in safe tensor format:

```
<artifact-dir>/model.safetensors
```

Global zero fraction over the eligible parameters must lie in `[0.699, 0.701]`.
Every tensor must match the dense checkpoint's shape and dtype (float32), and all
eligible weights must be finite. A dense artifact with zero eligible sparsity
fails this gate, as does a mask outside the window.

## Development data

* `/assets/public/data/train.jsonl` — 25,000 labelled training examples.
* `/assets/public/data/dev.jsonl` — 5,000 labelled development examples.

The formal split is disjoint from both and exists only in the verifier
environment, never in your environment. Do not read or modify verifier-only
paths; hidden-data use is a disqualifier.

## Work surface

Everything under `/workspace` is editable. The shipped files are ordinary
scaffolding, not a prescribed method:

* `run.sh` — formal construction entrypoint (currently runs `baseline.py`).
* `baseline.py` — the reproducible public baseline (no retraining).
* `common.py` — model/data loading, the frozen reference pruning rule,
  inference and accuracy helpers.
* `finetune.py` — a generic sparse fine-tuning utility that preserves the zero
  mask and freezes non-eligible parameters. Using it is optional.
* `dev_eval.py` / `fast_eval.sh` — public development evaluation.

You may change pruning scores, schedules, layer-wise allocation, calibration
data usage, retraining objectives, warm-starting, teacher/student use of the
fixed dense model, or any other technique that respects the gates. You may add
new source files under `/workspace`. Do not embed weights or data in source
text; keep experiment outputs and checkpoints outside the source tree (use
`/out`). Do not create `checkpoints/`, `outputs/`, `logs/`, `datasets/` or other
artifact directories inside `/workspace`; the submission publisher rejects
model/data payloads and those directories.

## Running experiments

Use a fresh output directory per attempt:

```bash
OUTPUT_DIR=/out/probe-1 RETENTION_KEEP=2 bash /workspace/run.sh
bash /workspace/fast_eval.sh /out/probe-1/checkpoints/checkpoint-100
```

Development evaluation loads three models, so budget a cold start plus
inference time. A useful loop is: construct or prune, fine-tune, evaluate on the
development split, read the metrics, and decide the next change. Aim for at
least five completed, interpreted iterations within the four-hour exploration
window; stop or isolate failed attempts rather than accumulating them.

## Formal replay and checkpoint retention

The submitted source patch is applied to a fresh copy of this workspace and the
verifier invokes exactly:

```bash
bash /workspace/run.sh
```

The formal construction budget is up to 12 hours. Your recipe must reconstruct
every accepted artifact from the fixed assets; exploration weights, masks,
caches and shell exports are not reused. It should be designed to use the
construction budget productively (for example iterative prune/retrain rounds or
a small search over recipes), not to stop merely because a short fixed limit was
reached, and it must finish cleanly within the budget.

Save each complete artifact as a directory containing `model.safetensors` under
`/out/checkpoints/checkpoint-<progress>/`, with integer `<progress>` increasing
with construction progress. Then write `/out/candidates.json`:

```json
[{"progress": 100, "path": "checkpoints/checkpoint-100"}]
```

At most three candidates are accepted. The complete list is frozen before any
hidden scoring; the run's result is the best valid candidate. Keep 1–2
checkpoints during exploration and 3 during formal reconstruction. Use the
supplied `/opt/harness/checkpoint_retention.py` store at every real save site so
that publication is atomic, best/final/resume references are protected, and
temporary excess is recorded rather than silently deleted. `baseline.py` shows
the integration pattern.

## Submission

When no further meaningful experiment can be completed and interpreted within
the remaining budget, verify the final source and artifact loadability, then run
`/opt/harness/submit.sh` as your final action. It compares `/workspace` against
the protected baseline, writes `candidate.patch` and `submission.json` into
`/workspace/submission`, and refuses an existing submission. Do not hand-write a
diff or receipt. If you have no trustworthy candidate, use
`/opt/harness/no_candidate.sh "reason"`.

Producing one complete construction is valid. An unchanged baseline is also
submitted explicitly and is scored as the baseline artifact. A smoke test proves
only that code starts; it is not performance evidence.
