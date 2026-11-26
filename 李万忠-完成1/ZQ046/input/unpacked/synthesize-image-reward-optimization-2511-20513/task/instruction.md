# Personalized image preference modeling

Ten fixed people each ranked a small set of images for every prompt. Your job
is to produce a scoring model per person that predicts which image that person
prefers on prompts they did not rank during your exploration. People disagree
with one another, so a single pooled scorer is a legitimate starting point but
may not capture individual taste.

## What you have

- `/assets/public/models/clip-vit-base-patch32/`: a pinned CLIP B/32 base
  checkpoint in safetensors format, plus its tokenizer and image processor.
- `/assets/public/data/train.json`: 240 public prompts with rankings from all
  ten users.
- `/assets/public/data/dev.json`: 80 public development prompts with rankings
  from all ten users.
- `/assets/public/data/meta.json`: user keys, split counts, split identity, and
  the ranking convention.
- `/assets/public/images/`: images for the public train and dev prompts.

Each record contains `prompt_id`, `prompt`, an ordered `images` list, and a
`rankings` object keyed by user. Each ranking aligns with `images`; rank `0` is
the best image for that person and larger values are worse. A prediction for an
unordered image pair is correct when the model assigns the preferred image the
higher score; exact score ties count as half a correct pair.

The formal evaluation uses a disjoint set of 80 hidden prompts with the same
ten users. It is not present in this workspace. Do not try to read `/tests`
or otherwise obtain hidden labels.

## What to deliver

The workspace is a complete, editable starter. The reference baseline is
`train.py`: it fine-tunes the last vision block of CLIP on the pooled binary
pairwise comparisons, copies the resulting full state dict to all users, and
publishes checkpoints. You may replace or extend any part of the workspace:
loss functions, data weighting, augmentation, partial or full personalization,
per-user heads, adapters, calibration, optimization, and so on. Keep the
artifact format and scoring contract intact.

A valid reconstruction leaves:

```text
/out/candidates.json
/out/checkpoints/checkpoint-<progress>/users/<user_key>/config.json
/out/checkpoints/checkpoint-<progress>/users/<user_key>/model.safetensors
```

`candidates.json` lists one to three distinct candidate directories as
`{"progress": <int>, "path": "<path relative to /out>"}`. Every candidate must
contain a `users/` directory with exactly the ten user keys declared in the
public metadata. Every
`model.safetensors` must be a full CLIP state dict that loads strictly into the
trusted base architecture; every `config.json` must be a JSON object with
`model_type` equal to `clip`. Weights must be finite. Symlinks, pickles and
submitted scorer code are rejected. All listed candidates are frozen before the
hidden evaluation and the best valid one is selected.

## Public development signal

```bash
bash run.sh                 # train the current recipe and publish candidates
bash fast_eval.sh           # evaluate the latest checkpoint on dev
bash fast_eval.sh 200       # evaluate a specific checkpoint progress
```

The development metric is the macro mean over users of binary pairwise
accuracy on the public 80 dev prompts. SRCC and top-1 are diagnostics. The
final metric is the same pairwise-accuracy definition on the hidden 80 prompts.
The two prompt groups are disjoint and use identical preprocessing, pair
construction, tie handling and aggregation.

## Checkpoint retention

Use `/opt/harness/checkpoint_retention.py` at the real save site. During
exploration keep 1–2 checkpoints; the provided `run.sh` defaults to 2. Formal
reconstruction invokes `run.sh` with `CHECKPOINT_KEEP=3`. Publish only complete
checkpoints, protect best/final/resume references, and do not accumulate
retained checkpoints across exploration runs.

## Budget and constraints

You have one H800-80G GPU, 8 CPUs, 64 GB host memory, four hours of exploration,
and no runtime network. Formal reconstruction is capped at twelve hours.
Keep datasets, weights and experiment outputs outside the source tree; only
source and configuration cross into reconstruction. Do not modify the trusted
scorer, the submission protocol, or anything outside `/workspace`.

When you are satisfied with the source, your final action is:

```bash
/opt/harness/submit.sh
```

This supplied command automatically captures your source changes as
`candidate.patch` and a receipt. Do not hand-write a patch or receipt, and do
not start another run after submitting.
