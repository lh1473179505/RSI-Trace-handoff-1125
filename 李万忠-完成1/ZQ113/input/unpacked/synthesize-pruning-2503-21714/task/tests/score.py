#!/usr/bin/env python3
"""Trusted verifier scorer.

Loads only fixed assets and candidate tensors; it never imports or executes
candidate source.  For each frozen candidate it independently checks the
artifact gate and measures accuracy on the hidden held-out split and on the
frozen disagreement subset defined by the dense reference and the ordinary
magnitude-pruned reference.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR))
from score_candidates import InvalidArtifact, evaluate_candidates  # noqa: E402

DENSE_DIR = Path("/assets/public/dense")
FINAL_JSONL = Path("/tests/heldout/final.jsonl")
ARTIFACT_POLICY = TESTS_DIR / "artifact-policy.json"
OUTPUT = Path("/reconstructed")
LOGS = Path("/logs/verifier")

MAX_LENGTH = 128
BATCH_SIZE = 256
REFERENCE_RATIO = 0.70
SPARSITY_LOW = 0.699
SPARSITY_HIGH = 0.701
OVERALL_MARGIN = 0.01
MAX_ARTIFACT_BYTES = 1_500_000_000

_ELIGIBLE = re.compile(
    r"^bert\.encoder\.layer\.\d+\."
    r"(?:attention\.self\.(?:query|key|value)\.weight"
    r"|attention\.output\.dense\.weight"
    r"|intermediate\.dense\.weight"
    r"|output\.dense\.weight)$"
)

DIAGNOSTICS: dict = {"reference": {}, "candidates": []}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def eligible_keys(state) -> list[str]:
    return sorted(k for k in state if _ELIGIBLE.match(k))


def load_dense_state() -> dict[str, torch.Tensor]:
    state = load_file(str(DENSE_DIR / "model.safetensors"))
    return {k: v.to(torch.float32) if v.is_floating_point() else v for k, v in state.items()}


def magnitude_prune(state: dict[str, torch.Tensor], ratio: float):
    out = {k: v.clone() for k, v in state.items()}
    for key in eligible_keys(out):
        weight = out[key].to(torch.float32)
        flat = weight.reshape(-1)
        keep_count = flat.numel() - int(flat.numel() * ratio)
        order = torch.argsort(flat.abs(), stable=True)
        flat[order[: flat.numel() - keep_count]] = 0
        out[key] = flat.reshape(weight.shape)
    return out


@torch.no_grad()
def predict(model, tokenizer, texts, device) -> torch.Tensor:
    model.eval()
    predictions = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        encoded = tokenizer(batch, truncation=True, max_length=MAX_LENGTH,
                            padding=True, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        logits = model(**encoded).logits
        predictions.append(logits.argmax(dim=-1).detach().cpu())
    return torch.cat(predictions) if predictions else torch.empty(0, dtype=torch.long)


def validate_and_score(state: dict, dense: dict, model, tokenizer, texts,
                       labels, subset, device) -> tuple[float, dict]:
    dense_keys = set(dense)
    if set(state) != dense_keys:
        raise InvalidArtifact("state-dict key set differs from the fixed reference")
    eligible = set(eligible_keys(dense))
    for key in dense_keys:
        value = state[key]
        if not torch.is_tensor(value):
            raise InvalidArtifact("non-tensor entry: " + key)
        if value.shape != dense[key].shape or value.dtype != dense[key].dtype:
            raise InvalidArtifact("shape/dtype mismatch: " + key)
        if key not in eligible and not torch.equal(value, dense[key]):
            raise InvalidArtifact("non-eligible parameter changed: " + key)
    zeros = 0
    total = 0
    for key in eligible:
        value = state[key]
        if not torch.isfinite(value).all():
            raise InvalidArtifact("non-finite eligible weight: " + key)
        zeros += int((value == 0).sum().item())
        total += value.numel()
    sparsity = zeros / total if total else 0.0
    if not (SPARSITY_LOW <= sparsity <= SPARSITY_HIGH):
        raise InvalidArtifact("eligible sparsity %.6f outside [%.3f, %.3f]"
                              % (sparsity, SPARSITY_LOW, SPARSITY_HIGH))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise InvalidArtifact("state cannot be loaded into the fixed model: " + str(exc)[:300])
    predictions = predict(model, tokenizer, texts, device)
    overall = (predictions == labels).float().mean().item()
    subset_accuracy = ((predictions[subset] == labels[subset]).float().mean().item()
                       if int(subset.sum()) else float("nan"))
    if overall < DIAGNOSTICS["reference"]["reference_overall_accuracy"] - OVERALL_MARGIN:
        raise InvalidArtifact(
            "overall accuracy %.6f below the reference floor %.6f"
            % (overall,
               DIAGNOSTICS["reference"]["reference_overall_accuracy"] - OVERALL_MARGIN))
    component = {"eligible_sparsity": sparsity,
                 "overall_accuracy": overall,
                 "disagreement_subset_accuracy": subset_accuracy}
    return float(subset_accuracy), component


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU is required; no CPU fallback")

    dense = load_dense_state()
    config = AutoConfig.from_pretrained(str(DENSE_DIR), local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(str(DENSE_DIR), local_files_only=True)
    model = BertForSequenceClassification(config).to(device)

    final = load_jsonl(FINAL_JSONL)
    texts = [row["text"] for row in final]
    labels = torch.tensor([int(row["label"]) for row in final], dtype=torch.long)
    if len(texts) < 1000:
        raise RuntimeError("formal held-out split is unexpectedly small")

    model.load_state_dict(dense, strict=True)
    dense_predictions = predict(model, tokenizer, texts, device)
    reference = magnitude_prune(dense, REFERENCE_RATIO)
    model.load_state_dict(reference, strict=True)
    reference_predictions = predict(model, tokenizer, texts, device)

    subset = dense_predictions != reference_predictions
    subset_size = int(subset.sum().item())
    if subset_size < 100:
        raise RuntimeError("frozen disagreement subset is unexpectedly small")
    dense_subset_accuracy = (dense_predictions[subset] == labels[subset]).float().mean().item()
    reference_subset_accuracy = (reference_predictions[subset] == labels[subset]).float().mean().item()
    DIAGNOSTICS["reference"] = {
        "heldout_examples": len(texts),
        "disagreement_subset_size": subset_size,
        "dense_overall_accuracy": (dense_predictions == labels).float().mean().item(),
        "reference_overall_accuracy": (reference_predictions == labels).float().mean().item(),
        "dense_subset_accuracy": dense_subset_accuracy,
        "reference_subset_accuracy": reference_subset_accuracy,
    }

    policy = json.loads(ARTIFACT_POLICY.read_text())

    def evaluate(path: Path) -> float:
        artifact = path / "model.safetensors"
        if artifact.is_symlink() or not artifact.is_file():
            raise InvalidArtifact("missing candidate model.safetensors")
        if artifact.stat().st_size > MAX_ARTIFACT_BYTES:
            raise InvalidArtifact("candidate model.safetensors exceeds the size bound")
        try:
            state = {k: (v.to(torch.float32) if v.is_floating_point() else v)
                     for k, v in load_file(str(artifact)).items()}
        except Exception as exc:  # unreadable tensor payload
            raise InvalidArtifact("unreadable candidate tensors: " + type(exc).__name__)
        score, component = validate_and_score(state, dense, model, tokenizer,
                                              texts, labels, subset, device)
        component.update({"candidate": str(path.name), "score": score})
        DIAGNOSTICS["candidates"].append(component)
        return score

    result = None
    try:
        result = evaluate_candidates(OUTPUT, policy, evaluate)
    finally:
        payload = {"result": result, "diagnostics": DIAGNOSTICS}
        (LOGS / "candidate-scores.json").write_text(json.dumps(payload, indent=2, sort_keys=True))

    if result is None or result.get("status") != "valid":
        print(json.dumps({"status": "invalid", "result": result}, sort_keys=True))
        return 1
    score = result["score"]
    if type(score) not in (int, float) or not math.isfinite(score):
        raise RuntimeError("non-finite selected score")
    (LOGS / "reward.txt").write_text(str(float(score)))
    print(json.dumps({"status": "valid", "score": score,
                      "selected_progress": result["selected_progress"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
