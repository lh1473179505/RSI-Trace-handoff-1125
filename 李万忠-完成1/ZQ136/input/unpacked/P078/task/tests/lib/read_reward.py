#!/usr/bin/env python3
"""Read the scalar out of a receipt the task's own evaluator wrote.

Used only by the tasks whose ``final_eval.py`` writes a receipt instead of
taking a ``--reward-path``. It computes nothing: it refuses anything that is not
an official receipt carrying a numeric ``score``, so a mock, a development or a
failed receipt can never become a reward.

stdlib only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--metric", default=None, help="required metric name, if known")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if not args.receipt.is_file():
        print(f"read_reward: no receipt at {args.receipt}", file=sys.stderr)
        return 2
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    kind = receipt.get("result_kind")
    if kind != "official" or not receipt.get("official"):
        print(
            f"read_reward: receipt result_kind={kind!r} official={receipt.get('official')!r}; "
            "only an official measurement may become a reward.",
            file=sys.stderr,
        )
        return 3
    if args.metric and receipt.get("metric") != args.metric:
        print(
            f"read_reward: receipt metric {receipt.get('metric')!r} is not the declared "
            f"{args.metric!r}.",
            file=sys.stderr,
        )
        return 4
    score = receipt.get("score")
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        print(f"read_reward: receipt has no numeric score: {score!r}", file=sys.stderr)
        return 5
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"{float(score):.10f}\n", encoding="utf-8")
    print(f"{float(score):.10f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
