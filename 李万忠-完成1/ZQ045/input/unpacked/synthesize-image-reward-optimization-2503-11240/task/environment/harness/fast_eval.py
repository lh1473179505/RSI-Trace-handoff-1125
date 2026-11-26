"""Public development measurement with the frozen scoring instrument.

Usage:
    /opt/harness/fast_eval.sh /out/trial-1/checkpoints/checkpoint-10
    /opt/harness/fast_eval.sh --base

The metric is the mean CLIP score over the 64 public development rows, using
the same deterministic DDIM/CLIP path as final scoring.  It is a diagnostic for
checkpoint selection; final prompts and seeds are never available here.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import scoring_common


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path,
                        help="exported checkpoint directory")
    parser.add_argument("--base", action="store_true",
                        help="measure the unmodified frozen backbone")
    parser.add_argument("--assets-dir", type=Path,
                        default=Path("/assets/public"))
    args = parser.parse_args(argv)
    if (args.checkpoint is None) == (not args.base):
        parser.error("pass exactly one checkpoint directory or --base")

    started = time.time()
    rows = scoring_common.load_rows(
        args.assets_dir / "prompts" / "dev.jsonl",
        expected_sha256=scoring_common.DEV_SHA256,
        expected_count=scoring_common.DEV_COUNT)
    adapter = None
    if not args.base:
        adapter = scoring_common.validate_adapter(args.checkpoint)
    pipe = scoring_common.load_pipeline(
        args.assets_dir / "models" / "stable-diffusion-v1-4")
    if adapter is not None:
        scoring_common.apply_adapter(pipe, args.checkpoint)
    clip, processor = scoring_common.load_clip(
        args.assets_dir / "models" / "clip-vit-h-14")
    metrics = scoring_common.evaluate_rows(pipe, clip, processor, rows)
    payload = {
        "status": "ok",
        "instrument": "dev-frozen-v1",
        "mode": "base" if adapter is None else "checkpoint",
        "checkpoint": None if adapter is None else str(args.checkpoint),
        "adapter": adapter,
        "rows": len(rows),
        "metrics": metrics,
        "wall_seconds": round(time.time() - started, 2),
    }
    print(json.dumps(payload, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (scoring_common.ArtifactError, scoring_common.DataError) as exc:
        print(json.dumps({"status": "invalid", "reason": str(exc)},
                         sort_keys=True, indent=2))
        sys.exit(2)
