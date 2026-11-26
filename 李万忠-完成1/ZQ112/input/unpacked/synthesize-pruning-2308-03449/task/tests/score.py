#!/usr/bin/env python3
"""Trusted final scorer for reconstructed structured-pruning artifacts.

The scorer never imports or executes candidate modules.  It reads only
config.json and model.safetensors from each candidate directory, rebuilds the
model from the fixed checkpoint config/tokenizer, strict-loads the tensors,
recomputes the structured mask from tensor values, and measures accuracy on a
held-out half of the official QNLI validation split.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import eval_spec
from score_candidates import InvalidArtifact, evaluate_candidates

BASE_MODEL = "/assets/public/base_model"
HELDOUT = "/tests/heldout/qnli_dev_b.jsonl"
POLICY = "/tests/artifact-policy.json"
REWARD = "/logs/verifier/reward.txt"
REPORT = "/logs/verifier/candidate-scores.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trusted final scoring")
    parser.add_argument("--output", default="/reconstructed")
    parser.add_argument("--policy", default=POLICY)
    parser.add_argument("--heldout", default=HELDOUT)
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--reward-path", default=REWARD)
    parser.add_argument("--report", default=REPORT)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    return parser.parse_args()


def load_rows(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row.get("question"), str) or not isinstance(row.get("sentence"), str):
                raise RuntimeError("held-out row is missing text fields")
            if int(row["label"]) not in (0, 1):
                raise RuntimeError("held-out labels must be binary")
            rows.append(row)
    if not rows:
        raise RuntimeError("held-out split is empty")
    return rows


def atomic_write(path: str, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(target)


def main() -> int:
    args = parse_args()
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for trusted scoring")
    device = "cuda"

    with open(args.policy, "r", encoding="utf-8") as handle:
        policy = json.load(handle)
    rows = load_rows(args.heldout)
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.cls_token

    structures = {}

    def evaluate(candidate_path) -> float:
        try:
            state, config, measured = eval_spec.validate_artifact(candidate_path, args.base)
            structures[str(candidate_path)] = measured
            model = eval_spec.build_model(config, state, device=device)
            try:
                accuracy = eval_spec.evaluate_accuracy(
                    model, tokenizer, rows, device=device,
                    max_length=args.max_length, batch_size=args.batch_size,
                )
            finally:
                del model
                torch.cuda.empty_cache()
        except ValueError as exc:
            raise InvalidArtifact(str(exc))
        if not math.isfinite(accuracy):
            raise InvalidArtifact("non-finite accuracy")
        return float(accuracy)

    result = evaluate_candidates(Path(args.output), policy, evaluate)
    diagnostics = {
        "schema_version": 1,
        "heldout_examples": len(rows),
        "heldout_sha256_note": "fixed split identity recorded at image build",
        "policy": str(args.policy),
        "structural": structures,
        "result": result,
    }
    atomic_write(args.report, json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    if result["status"] != "valid" or result["score"] is None:
        sys.stderr.write("no valid candidate artifact\n")
        return 1
    atomic_write(args.reward_path, "%.10f\n" % float(result["score"]))
    sys.stdout.write(json.dumps({"score": result["score"],
                                 "selected_progress": result["selected_progress"]},
                                sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
