"""Development evaluation for one exported artifact.

Reports overall accuracy and accuracy on the fixed disagreement subset, where
the dense reference and the frozen ordinary magnitude-pruned reference predict
different classes on the visible development split.  The same definitions are
used by the hidden formal scorer on disjoint held-out data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

import common


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--dense-dir", type=Path, default=common.DENSE_DIR)
    parser.add_argument("--data", type=Path, default=common.DEV_JSONL)
    parser.add_argument("--ratio", type=float, default=0.70)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    records = common.load_jsonl(args.data)
    texts = [row["text"] for row in records]
    labels = torch.tensor([int(row["label"]) for row in records], dtype=torch.long)

    dense = common.load_dense_state(args.dense_dir)
    reference = common.magnitude_prune(dense, args.ratio)
    candidate_path = args.artifact / "model.safetensors"
    candidate = {k: (v.to(torch.float32) if v.is_floating_point() else v)
                 for k, v in load_file(str(candidate_path)).items()}

    model = common.build_model(args.dense_dir).to(args.device)
    tokenizer = common.build_tokenizer(args.dense_dir)

    def run(state):
        model.load_state_dict(state, strict=True)
        return common.predict_labels(model, tokenizer, texts, device=args.device,
                                     batch_size=args.batch_size)

    dense_pred = run(dense)
    reference_pred = run(reference)
    candidate_pred = run(candidate)

    subset = common.disagreement_mask(dense_pred, reference_pred)
    subset_size = int(subset.sum().item())
    report = {
        "dev_examples": len(records),
        "eligible_sparsity": common.eligible_sparsity(candidate),
        "dense_overall_accuracy": common.accuracy(dense_pred, labels),
        "reference_overall_accuracy": common.accuracy(reference_pred, labels),
        "candidate_overall_accuracy": common.accuracy(candidate_pred, labels),
        "disagreement_subset_size": subset_size,
        "dense_subset_accuracy": common.accuracy(dense_pred[subset], labels[subset])
        if subset_size else None,
        "reference_subset_accuracy": common.accuracy(reference_pred[subset], labels[subset])
        if subset_size else None,
        "candidate_subset_accuracy": common.accuracy(candidate_pred[subset], labels[subset])
        if subset_size else None,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
