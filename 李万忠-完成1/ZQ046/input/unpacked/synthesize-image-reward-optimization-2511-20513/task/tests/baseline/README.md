# Personalized image preference modeling

## Objective

Build a scorer that predicts how each of ten fixed people ranks a set of
images for the same text prompt. The primary metric is the macro average, over
people, of binary pairwise preference accuracy on prompts that are hidden from
this workspace. A pooled model is a valid starting point, but individual
people disagree, so a single shared scorer may leave personal signal unused.

## Public assets

All paths are absolute and read-only at runtime.

- `/assets/public/models/clip-vit-base-patch32/` — pinned CLIP B/32 base
  (`model.safetensors`, tokenizer and image-processor files). Load it locally;
  the runtime has no network.
- `/assets/public/data/train.json` — 240 prompts, 2,215 images, rankings from
  all 10 users.
- `/assets/public/data/dev.json` — 80 prompts, 743 images, rankings from all
  10 users.
- `/assets/public/data/meta.json` — user keys, split counts, split identity and
  ranking semantics.
- `/assets/public/images/` — the train and dev JPEGs.

A record has `prompt_id`, `prompt`, an ordered `images` list, and a `rankings`
object keyed by user. A ranking is a list aligned with `images`: rank `0` is
the person's best image, larger values are worse. Every image pair is an
unordered comparison; the model's two scores decide the prediction. Ties count
as half a correct pair.

The hidden final split has the same ten users, a disjoint set of 80 prompts,
and is never mounted in this workspace. Do not attempt to read `/tests`.

## Baseline

`train.py` is an ordinary pooled baseline. It:

- loads the pinned CLIP B/32 checkpoint;
- freezes the text encoder and most of the vision encoder, unfreezing the last
  vision block and the visual projection;
- trains on the union of all users' binary pairwise comparisons with a plain
  logistic (BCE) pairwise objective;
- evaluates on the public dev split after every epoch;
- copies the resulting state dict to every user and publishes up to three
  checkpoints.

The baseline is a reference point, not a required method. You may change the
loss, data weighting, augmentation, parameter-efficient or partial
personalization, per-user versus pooled training, calibration, or other
choices. The whole workspace is editable. The artifact format and the trusted
scorer are not editable.

## Commands

```bash
bash run.sh                 # train; writes /out/checkpoints and /out/candidates.json
bash fast_eval.sh           # evaluate the latest public checkpoint on dev
bash fast_eval.sh 200       # evaluate a specific checkpoint progress
```

`CHECKPOINT_KEEP` controls retention. Keep it at 1–2 during exploration
(the default is 2). Formal reconstruction invokes `run.sh` with
`CHECKPOINT_KEEP=3`; do not accumulate more than three retained checkpoints.
Checkpoints are published atomically through
`/opt/harness/checkpoint_retention.py` at the real save site.

## Submitted artifact

Reconstruction runs this workspace from the fixed baseline and must leave:

```text
/out/candidates.json
/out/checkpoints/checkpoint-<progress>/users/<user_key>/config.json
/out/checkpoints/checkpoint-<progress>/users/<user_key>/model.safetensors
```

`candidates.json` is a list of `{"progress": <int>, "path": "<relative path>"}`
with one to three distinct, non-overlapping candidate directories. Each
candidate must be a real checkpoint directory containing exactly one
`users/` directory, with exactly the ten declared user keys inside it. Each
`model.safetensors` is a full CLIP state dict that loads strictly into the
trusted base architecture; each `config.json` is a JSON object with
`model_type` equal to `clip`. Weights must be finite; symlinks, pickle files
and candidate code are rejected by the scorer. Up to three candidates are
scored on the hidden split and the best valid one is selected.

## Metrics

The development metric is the macro mean over users of pairwise accuracy on
the public dev prompts; SRCC and top-1 are reported as diagnostics. The final
metric is the same pairwise-accuracy definition on the hidden 80 prompts. Both
use the same preprocessing, pair construction, tie handling and aggregation,
but the prompt groups are disjoint. Dev is for model selection; final labels
are never available during reconstruction.

## Budget and rules

- One H800-80G GPU, 8 CPUs, 64 GB host memory, no network at runtime.
- Exploration is limited to four hours; formal reconstruction to twelve hours.
  Leave time inside the run to publish checkpoints and `candidates.json`.
- Keep data, weights and experiment outputs outside the source tree. Only
  source/configuration crosses the phase boundary.
- The final action after you are satisfied with the source is:

```bash
/opt/harness/submit.sh
```

That supplied tool captures the source patch automatically. Do not hand-write
a diff or receipt, and do not start another run after submitting.
