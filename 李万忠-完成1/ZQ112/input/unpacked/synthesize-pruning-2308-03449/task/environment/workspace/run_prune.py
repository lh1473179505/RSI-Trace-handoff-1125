#!/usr/bin/env python3
"""Build one compressed artifact and publish it through the retention helper.

The default recipe is the shipped magnitude baseline.  Editing or replacing this
file (and anything else under prunelib/) is the intended way to improve the
submitted recipe.  Whatever the recipe is, it must end by publishing a candidate
directory containing ``config.json`` and ``model.safetensors`` and by listing at
most three candidates in ``<output>/candidates.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Structured encoder pruning recipe")
    parser.add_argument("--base", default="/assets/public/base_model")
    parser.add_argument("--calibration", default="/assets/public/calibration/qnli_calibration.jsonl")
    parser.add_argument("--output", default="/out")
    parser.add_argument("--keep", type=int, default=2, choices=(1, 2, 3),
                        help="checkpoint retention during this run (1-2 explore, 3 clean reconstruct)")
    parser.add_argument("--target", type=float, default=0.70)
    parser.add_argument("--progress", type=int, default=100)
    args = parser.parse_args()
    if not 0.699 <= args.target <= 0.701:
        parser.error("--target must stay inside the fixed compression window [0.699, 0.701]")
    return args


def require_gpu() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required: this recipe is a GPU construction procedure")
    if torch.cuda.device_count() != 1:
        raise SystemExit("exactly one CUDA device is expected, found %d" % torch.cuda.device_count())


def atomic_write_json(path: Path, payload) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def main() -> int:
    args = parse_args()
    require_gpu()

    from prunelib import model_io, prune_baseline, spec
    from prunelib.model_io import add_harness_path

    add_harness_path()
    from checkpoint_retention import CheckpointStore

    started = time.time()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    model, state, config_dict = model_io.load_base_model(args.base, device="cuda")
    del model
    import torch

    torch.cuda.empty_cache()

    mask = prune_baseline.build_mask(state, target=args.target)
    prune_baseline.apply_mask(state, mask)
    measured = spec.measure_structure(state)
    spec.check_window(measured)
    if measured["removed_heads"] != len(mask["removed_heads"]):
        raise SystemExit("head accounting mismatch after applying the mask")
    if measured["removed_neurons"] != len(mask["removed_neurons"]):
        raise SystemExit("neuron accounting mismatch after applying the mask")

    store = CheckpointStore(output / "checkpoints", keep=args.keep)
    checkpoint = model_io.publish_checkpoint(
        store,
        progress=args.progress,
        pins=("final",),
        state=state,
        config_dict=config_dict,
        summary={
            "recipe": "magnitude-one-shot-baseline",
            "method": "global squared-weight magnitude, structured heads and FFN neurons",
            "calibration_used": False,
            "removed_heads": measured["removed_heads"],
            "removed_neurons": measured["removed_neurons"],
            "compression": measured["compression"],
        },
    )

    # Re-read the published bytes and re-measure before advertising the candidate.
    from safetensors.torch import load_file

    reloaded = load_file(str(checkpoint / "model.safetensors"), device="cpu")
    rechecked = spec.measure_structure(reloaded)
    spec.check_window(rechecked)
    if float(rechecked["compression"]) != float(measured["compression"]):
        raise SystemExit("published artifact does not round-trip the measured compression")

    relative = checkpoint.relative_to(output).as_posix()
    atomic_write_json(output / "candidates.json", [{"progress": args.progress, "path": relative}])
    atomic_write_json(output / "prune_report.json", {
        "schema_version": 1,
        "recipe": "magnitude-one-shot-baseline",
        "target": args.target,
        "measured": measured,
        "checkpoint": relative,
        "keep": args.keep,
        "elapsed_seconds": round(time.time() - started, 3),
        "device": torch.cuda.get_device_name(0),
    })
    print(json.dumps({"candidate": relative, "compression": measured["compression"],
                      "removed_heads": measured["removed_heads"],
                      "removed_neurons": measured["removed_neurons"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
