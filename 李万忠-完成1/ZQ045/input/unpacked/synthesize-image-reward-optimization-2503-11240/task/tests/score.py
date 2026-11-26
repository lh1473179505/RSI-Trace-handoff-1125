"""Trusted verifier: validate the reconstruction output and score its frozen
candidate checkpoint set on the held-out final prompt stream.

The scorer reads only the pinned assets, the frozen row stream and the tensor
files named by /reconstructed/candidates.json.  It never imports or executes
submitted source, and it ignores any self-reported metric written by the
candidate.  A candidate that is not a small finite LoRA adapter is excluded as
an invalid artifact; infrastructure failures abort without a reward.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch

TESTS_DIR = Path("/tests")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import scoring_common
from score_candidates import InvalidArtifact, evaluate_candidates

MANIFEST_SHA256 = "c8ac5c5cad293a14dc7aa8ca81eb5d8b43cdf8f85d4c199d2a339ab061b2ad8a"
GLOBAL_SPLIT_SHA256 = "dd9c75363a32a8e6925f7be8764e6bfd7778302bad0b1b0293661b7bf51342e2"
EXPECTED_COUNTS = {"train": 125, "dev": 64, "final": 256}
METRIC_NAME = "mean_clip_score_final256"


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def atomic_json(path, payload):
    atomic_write(path, (json.dumps(payload, sort_keys=True, indent=2) + "\n")
                 .encode("utf-8"))


def verify_frozen_inputs(tests_dir, assets_dir):
    """Confirm the manifest, global split identity and final rows are pinned."""
    manifest_path = tests_dir / "assets_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("Pinned asset manifest is missing")
    actual = scoring_common.sha256_file(manifest_path)
    if actual != MANIFEST_SHA256:
        raise RuntimeError("Pinned asset manifest identity mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_path = tests_dir / "expected_split.json"
    if expected_path.is_symlink() or not expected_path.is_file():
        raise RuntimeError("Frozen split identity is missing")
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    if expected.get("global_split_sha256") != GLOBAL_SPLIT_SHA256:
        raise RuntimeError("Frozen global split identity mismatch")
    if expected.get("final_stream_sha256") != scoring_common.FINAL_SHA256:
        raise RuntimeError("Frozen final stream identity mismatch")
    if expected.get("counts") != EXPECTED_COUNTS:
        raise RuntimeError("Frozen split counts mismatch")

    identity_path = tests_dir / "heldout" / "global_split_identity.json"
    expected_identity_file = manifest["derived"]["global_identity_file"]
    if identity_path.is_symlink() or not identity_path.is_file():
        raise RuntimeError("Global split identity file is missing")
    if scoring_common.sha256_file(identity_path) != expected_identity_file["sha256"]:
        raise RuntimeError("Global split identity file was modified")
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    if (identity.get("global_split_sha256") != GLOBAL_SPLIT_SHA256
            or identity.get("counts") != EXPECTED_COUNTS):
        raise RuntimeError("Global split identity content mismatch")

    rows = scoring_common.load_rows(
        tests_dir / "heldout" / "final_stream.json",
        expected_sha256=scoring_common.FINAL_SHA256,
        expected_count=scoring_common.FINAL_COUNT)
    return manifest, rows


def write_reward(score, reward_path, compatibility_path=None):
    text = "%.10f\n" % score
    atomic_write(reward_path, text.encode("utf-8"))
    if compatibility_path is not None:
        atomic_write(compatibility_path, text.encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/reconstructed"))
    parser.add_argument("--assets-dir", type=Path, default=Path("/assets/public"))
    parser.add_argument("--tests-dir", type=Path, default=TESTS_DIR)
    parser.add_argument("--policy", type=Path,
                        default=TESTS_DIR / "artifact-policy.json")
    parser.add_argument("--diagnostics", type=Path,
                        default=Path("/logs/verifier/candidate-scores.json"))
    parser.add_argument("--reward", type=Path,
                        default=Path("/logs/verifier/reward.txt"))
    parser.add_argument("--reward-compat", type=Path,
                        default=Path("/logs/verifier/reward"))
    args = parser.parse_args(argv)
    started = time.time()

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA GPU is required for trusted scoring")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    tests_dir = args.tests_dir
    manifest, rows = verify_frozen_inputs(tests_dir, args.assets_dir)
    asset_report = scoring_common.verify_model_assets(
        args.assets_dir, manifest)
    policy = json.loads(args.policy.read_text(encoding="utf-8"))

    model_dir = args.assets_dir / "models" / "stable-diffusion-v1-4"
    clip, processor = scoring_common.load_clip(
        args.assets_dir / "models" / "clip-vit-h-14")

    # Frozen baseline diagnostic: the same instrument measured with no adapter.
    base_pipe = scoring_common.load_pipeline(model_dir)
    try:
        base_metrics = scoring_common.evaluate_rows(
            base_pipe, clip, processor, rows)
    finally:
        del base_pipe
        torch.cuda.empty_cache()

    diagnostics = {
        "schema_version": 1,
        "metric": METRIC_NAME,
        "rows": len(rows),
        "final_stream_sha256": scoring_common.FINAL_SHA256,
        "global_split_sha256": GLOBAL_SPLIT_SHA256,
        "asset_report": asset_report,
        "base": base_metrics,
        "candidate_metrics": {},
        "policy": policy,
        "instrument": {
            "steps": scoring_common.STEPS,
            "guidance_scale": scoring_common.GUIDANCE,
            "eta": scoring_common.EVAL_ETA,
            "batch_size": scoring_common.DEFAULT_BATCH,
            "clip_precision": "float32",
        },
    }

    def evaluate(path):
        path = Path(path)
        try:
            adapter = scoring_common.validate_adapter(path)
        except scoring_common.ArtifactError as exc:
            raise InvalidArtifact(str(exc))
        pipe = scoring_common.load_pipeline(model_dir)
        try:
            try:
                scoring_common.apply_adapter(pipe, path)
            except scoring_common.ArtifactError as exc:
                raise InvalidArtifact(str(exc))
            metrics = scoring_common.evaluate_rows(
                pipe, clip, processor, rows)
        finally:
            del pipe
            torch.cuda.empty_cache()
        diagnostics["candidate_metrics"][str(path)] = {
            "adapter": adapter, "metrics": metrics}
        return metrics["mean_clip_score"]

    try:
        result = evaluate_candidates(args.output, policy, evaluate)
    except ValueError as exc:
        diagnostics.update(status="protocol_error", error=str(exc),
                           wall_seconds=round(time.time() - started, 2))
        atomic_json(args.diagnostics, diagnostics)
        raise
    except Exception as exc:
        diagnostics.update(status="scorer_error", error=repr(exc),
                           traceback=traceback.format_exc(),
                           wall_seconds=round(time.time() - started, 2))
        atomic_json(args.diagnostics, diagnostics)
        raise

    score = result.get("score")
    diagnostics.update(
        status=result.get("status"),
        result=result,
        selected_score=score,
        wall_seconds=round(time.time() - started, 2))
    atomic_json(args.diagnostics, diagnostics)

    if result.get("status") != "valid":
        print(json.dumps({"status": "invalid",
                          "reason": "no valid candidate checkpoint"},
                         sort_keys=True))
        return 2
    if type(score) not in (int, float) or not math.isfinite(score):
        raise RuntimeError("Selected candidate score is not finite")
    write_reward(float(score), args.reward, args.reward_compat)
    print(json.dumps({"status": "valid", "score": float(score),
                      "selected_progress": result.get("selected_progress"),
                      "candidates": len(result.get("candidates", []))},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
