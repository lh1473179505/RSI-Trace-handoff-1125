#!/usr/bin/env python3
"""Trusted development evaluator: QNLI dev-A accuracy + structural gate.

This helper is outside the editable workspace.  It loads the artifact's
config.json/model.safetensors, rebuilds the model from the fixed config, and
scores the fixed dev-A split.  It is a feedback signal only; the final score is
computed by /tests/score.py on a disjoint hidden split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import eval_spec

DEV_A = "/assets/dev/qnli_dev_a.jsonl"
BASE_MODEL = "/assets/public/base_model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Development accuracy for one artifact")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=DEV_A)
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--out", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--device", default="cuda" if _cuda() else "cpu")
    return parser.parse_args()


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoTokenizer

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    state, config, measured = eval_spec.validate_artifact(args.checkpoint, args.base)
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.cls_token
    rows = []
    with open(args.data, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("empty development split: %s" % args.data)
    model = eval_spec.build_model(config, state, device=args.device)
    accuracy = eval_spec.evaluate_accuracy(
        model, tokenizer, rows, device=args.device,
        max_length=args.max_length, batch_size=args.batch_size,
    )
    report = {
        "schema_version": 1,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": str(Path(args.data).resolve()),
        "examples": len(rows),
        "accuracy": accuracy,
        "structural": measured,
        "gate": "valid",
        "device": args.device,
    }
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
