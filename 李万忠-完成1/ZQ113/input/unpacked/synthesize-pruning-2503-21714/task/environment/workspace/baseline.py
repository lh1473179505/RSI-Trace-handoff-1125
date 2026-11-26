"""Shipped ordinary reference: one-shot layerwise magnitude pruning.

Reads the fixed dense checkpoint, removes the smallest-magnitude weights per
eligible tensor until the requested fraction of eligible parameters is zero,
and exports one complete sparse state dictionary.  No retraining happens here.

This is the reproducible public baseline (a magnitude-pruning-at-initialization
style method).  It is not a restriction on the candidate's recipe.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import common

sys.path.insert(0, "/opt/harness")
from checkpoint_retention import CheckpointStore  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/out"))
    parser.add_argument("--dense-dir", type=Path, default=common.DENSE_DIR)
    parser.add_argument("--ratio", type=float, default=0.70)
    parser.add_argument("--keep", type=int, default=3,
                        help="Checkpoint retention during this construction (1-3)")
    parser.add_argument("--progress", type=int, default=100)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    dense = common.load_dense_state(args.dense_dir)
    pruned = common.magnitude_prune(dense, args.ratio)
    sparsity = common.eligible_sparsity(pruned)

    store = CheckpointStore(output / "checkpoints", keep=args.keep)
    with store.saving(progress=args.progress, pins=("final",)) as staging:
        common.save_state(pruned, staging / "model.safetensors")
        (staging / "meta.json").write_text(json.dumps({
            "recipe": "layerwise_magnitude",
            "ratio": args.ratio,
            "eligible_sparsity": sparsity,
            "progress": args.progress,
        }, sort_keys=True))

    manifest = [{"progress": args.progress,
                 "path": "checkpoints/checkpoint-" + str(args.progress)}]
    (output / "candidates.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps({"artifact": manifest[0]["path"], "eligible_sparsity": sparsity}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
