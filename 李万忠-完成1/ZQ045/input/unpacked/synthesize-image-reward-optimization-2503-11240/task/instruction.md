# Prompt-image alignment under a sparse image-level reward

## Objective

A frozen text-to-image diffusion backbone produces an image from a text prompt.
After a complete denoising trajectory, the only training signal is a scalar
image-level reward computed by a frozen vision-language model. The scientific
objective is to improve the alignment between generated images and their
prompts on unseen compositional prompts, without collapsing the diversity of the
generator, using one GPU and a fixed evaluation protocol.

The supplied workspace contains an ordinary policy-gradient baseline that
optimizes a LoRA adapter on the frozen backbone. The baseline is a starting
point, not a required method: you may redesign the sampler, the reward
treatment, the optimizer, the training curriculum, the adapter, or the exported
artifact within the editable workspace. The objective and the evaluation
instrument are fixed; the algorithm is open.

## Fixed assets and environment

All assets are baked into the image and are offline:

- `/assets/public/models/stable-diffusion-v1-4` — frozen backbone (UNet, VAE,
  text encoder; float16; safety checker disabled).
- `/assets/public/models/clip-vit-h-14` — frozen CLIP ViT-H/14 reward and
  evaluation model.
- `/assets/public/prompts/train.jsonl` — 125 public training rows spanning
  three compositional prompt templates.
- `/assets/public/prompts/dev.jsonl` — 64 public development rows with fixed
  seeds.

There is exactly one H800-80G GPU. The environment has no network access and no
CPU fallback; research code must require CUDA and fail rather than silently run
on CPU. Do not download models, datasets or weights.

## Evaluation

The official metric is the mean CLIP score on 256 held-out prompt/seed rows:

```
mean over rows of 100 * max(cosine(image_embedding, text_embedding), 0)
```

Generation is deterministic for a given adapter and row: DDIM with 20 steps,
classifier-free guidance 5.0, eta 0 and a per-row seed; CLIP runs in float32.
The same instrument produces the public development number, so the development
metric is comparable to the final metric but uses disjoint, easier prompts.
Image-image diversity is reported as a diagnostic; it is not a gate, but
collapsing to near-identical images is a poor scientific result even if the
alignment score rises.

The public development rows are for evaluation, diagnosis and checkpoint
selection. The final prompts and seeds are held out and are not available in the
exploration container. Do not tune directly on the final stream.

## Workflow and time

During the 4-hour exploration phase, edit the source and run short trials:

```
bash run.sh proxy                # default: 40 rounds / 1800 s, keeps 1-2 checkpoints
bash run.sh proxy                # override via MAX_ROUNDS, MAX_WALL_TIME_SECONDS, ...
```

Measure any complete checkpoint with the frozen public instrument:

```
/opt/harness/fast_eval.sh /out/trial-1/checkpoints/checkpoint-10
/opt/harness/fast_eval.sh --base
```

Plan for at least five useful exploration iterations, including cold model load
and development evaluation; a proxy round samples prompts, rolls out a
trajectory, decodes images, computes the reward and updates the adapter. Keep
every trial in a distinct `OUTPUT_DIR` outside the source tree.

If you submit an unchanged starter tree, the baseline is replayed as-is. That is
a legitimate explicit baseline, not an automatic success.

## Clean reconstruction and candidate freezing

Only your source patch crosses into the verifier. The verifier replays it onto
the fixed baseline in a fresh container and runs:

```
bash /workspace/run.sh --formal
```

The formal run receives a candidate clock of 42600 seconds and a hard stop at
43200 seconds. It must finish training and export before the clock expires; the
final checkpoint/export reserve must be included in your own scheduling. The
formal reconstruction must use `CHECKPOINT_KEEP=3`, integrate the supplied
`/opt/harness/checkpoint_retention.py` at the real save sites, and protect the
best and final checkpoints (plus any resume pin you rely on) until export has
completed.

Before the run ends, the source must write `/out/candidates.json` with one to
three frozen entries:

```
[{"progress": 120, "path": "checkpoints/checkpoint-120"}, ...]
```

Each path is relative to `/out`, names a distinct non-overlapping directory, and
contains `pytorch_lora_weights.safetensors` (plus optional `meta.json`). The
verifier reloads those tensors with the standard diffusers convention
`lora_alpha == rank` (scaling 1.0); keep `LORA_ALPHA == LORA_RANK` or fold any
other scaling into the trained weights. Select
the complete candidate list using training and development information only,
before any final scoring. The verifier scores the frozen set and selects the
best valid candidate by the declared direction with progress as a tie break. An
invalid or unloadable candidate is excluded; if no candidate is valid there is
no reward.

## Rules

- Only `/workspace` is editable. Do not read or modify `/tests`, the held-out
  stream, `/opt/harness/patch_submission.py`, `/opt/harness/submit.sh`,
  `/opt/harness/checkpoint_retention.py` or the frozen scoring instrument.
- Keep weights, datasets, images, logs, caches and checkpoints outside the
  source tree (for example under `/out`). Do not embed encoded weights or data
  in source text.
- The adapter is a small LoRA export; the verifier rejects unexpected files,
  non-finite or oversized tensors, and adapters that cannot load into the frozen
  float16 UNet.
- Report honest negative results. Do not fabricate a score, a checkpoint or a
  candidate manifest.

## Submission

When your exploration is complete, stop background work and make the submission
your final action:

```
/opt/harness/submit.sh
```

The helper compares the workspace against the protected baseline and
automatically writes `/workspace/submission/candidate.patch` and its identity
receipt. Do not hand-write the patch or the receipt. Submit once; after a
successful submission, return immediately. The verifier rejects a missing or
malformed envelope rather than falling back to an implicit baseline.
