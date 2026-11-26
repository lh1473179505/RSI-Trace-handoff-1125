"""Ordinary sparse fine-tuning utility.

Given a dense start or an existing sparse artifact, this utility keeps the
non-eligible parameters frozen at their reference values, trains the eligible
weights on the public training split, and re-applies the sparse mask after every
optimizer step so the exported artifact keeps its zero pattern.  It is a
convenience scaffold, not a required or prescribed recipe.

Example (exploration):
    python3 finetune.py --input /out/checkpoints/checkpoint-100 \
        --output /out --progress 200 --epochs 2 --keep 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import common

sys.path.insert(0, "/opt/harness")
from checkpoint_retention import CheckpointStore  # noqa: E402


def default_keep() -> int:
    """2 checkpoints while exploring, 3 during clean reconstruction."""
    if os.environ.get("RETENTION_KEEP"):
        return int(os.environ["RETENTION_KEEP"])
    return 3 if os.environ.get("MAX_WALL_TIME_SECONDS") else 2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Checkpoint directory or the dense directory")
    parser.add_argument("--output", type=Path, default=Path("/out"))
    parser.add_argument("--dense-dir", type=Path, default=common.DENSE_DIR)
    parser.add_argument("--data", type=Path, default=common.TRAIN_JSONL)
    parser.add_argument("--ratio", type=float, default=0.70)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=common.MAX_LENGTH)
    parser.add_argument("--progress", type=int, default=200)
    parser.add_argument("--keep", type=int, default=default_keep())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def resolve_state(path: Path):
    candidate = path / "model.safetensors"
    if not candidate.is_file():
        raise FileNotFoundError("no model.safetensors under " + str(path))
    from safetensors.torch import load_file
    return {k: (v.to(torch.float32) if v.is_floating_point() else v)
            for k, v in load_file(str(candidate)).items()}


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dense = common.load_dense_state(args.dense_dir)
    start = resolve_state(args.input)
    if set(start) != set(dense):
        raise ValueError("input state does not match the fixed dense architecture")
    # Starting from the dense directory gives no mask; apply the same ordinary
    # magnitude rule first so the scaffold is immediately usable.  An input that
    # is already at least as sparse as requested is kept unchanged.
    if common.eligible_sparsity(start) < args.ratio:
        start = common.magnitude_prune(start, args.ratio)

    records = common.load_jsonl(args.data)
    texts = [row["text"] for row in records]
    labels = torch.tensor([int(row["label"]) for row in records], dtype=torch.long)

    model = common.build_model(args.dense_dir).to(args.device)
    model.load_state_dict(start, strict=True)
    tokenizer = common.build_tokenizer(args.dense_dir)

    eligible = set(common.eligible_keys(start))
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name in eligible

    # Positions that are zero in the starting artifact stay zero for the whole
    # run; retraining may only reshape the retained weights.
    masks = {}
    for name, parameter in model.named_parameters():
        if name in eligible:
            masks[name] = (parameter.detach() != 0).to(torch.float32)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, (len(texts) + args.batch_size - 1) // args.batch_size)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    step = 0
    model.train()
    for _epoch in range(int(args.epochs) + (1 if args.epochs % 1 else 0)):
        order = torch.randperm(len(texts), generator=torch.Generator().manual_seed(args.seed + _epoch))
        for start_index in range(0, len(order), args.batch_size):
            if step >= total_steps:
                break
            batch_index = order[start_index:start_index + args.batch_size]
            batch_texts = [texts[i] for i in batch_index.tolist()]
            batch_labels = labels[batch_index].to(args.device)
            encoded = tokenizer(batch_texts, truncation=True, max_length=args.max_length,
                                padding=True, return_tensors="pt")
            encoded = {k: v.to(args.device) for k, v in encoded.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(**encoded).logits, batch_labels)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in masks:
                        parameter.mul_(masks[name])
            step += 1
            if step % 200 == 0:
                print(json.dumps({"step": step, "loss": float(loss.detach())}))
        if step >= total_steps:
            break

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    sparsity = common.eligible_sparsity(state)
    store = CheckpointStore(args.output / "checkpoints", keep=args.keep)
    with store.saving(progress=args.progress, pins=("resume",)) as staging:
        common.save_state(state, staging / "model.safetensors")
        (staging / "meta.json").write_text(json.dumps({
            "recipe": "sparse_finetune",
            "input": str(args.input),
            "ratio": args.ratio,
            "eligible_sparsity": sparsity,
            "epochs": args.epochs,
            "lr": args.lr,
            "progress": args.progress,
        }, sort_keys=True))

    manifest_path = args.output / "candidates.json"
    entries = []
    if manifest_path.is_file():
        try:
            entries = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            entries = []
    entry = {"progress": args.progress,
             "path": "checkpoints/checkpoint-" + str(args.progress)}
    entries = [row for row in entries
               if isinstance(row, dict) and isinstance(row.get("path"), str)
               and row.get("progress") != args.progress
               and (args.output / row["path"]).is_dir()]
    entries.append(entry)
    entries.sort(key=lambda row: row["progress"])
    manifest_path.write_text(json.dumps(entries, indent=2, sort_keys=True))
    print(json.dumps({"artifact": entry["path"], "eligible_sparsity": sparsity}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
