"""Trusted final scorer for per-user CLIP preference artifacts.

Reads only JSON and safetensors from /reconstructed. It never imports candidate
code and never trusts self-reported metrics. The frozen artifact policy drives
the unchanged score_candidates helper.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_candidates import InvalidArtifact, evaluate_candidates

MAX_CONFIG_BYTES = 1024 * 1024
MAX_WEIGHTS_BYTES = 1_500_000_000
REQUIRED = {"config.json", "model.safetensors"}


def fail(message):
    raise InvalidArtifact(message)


def sha256_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_candidate_tree(candidate, users):
    if candidate.is_symlink() or not candidate.is_dir():
        fail("candidate must be a real directory")
    entries = list(candidate.iterdir())
    if {entry.name for entry in entries} != {"users"}:
        fail("candidate must contain exactly one users directory")
    user_root = candidate / "users"
    if user_root.is_symlink() or not user_root.is_dir():
        fail("candidate users entry must be a real directory")
    if {entry.name for entry in user_root.iterdir()} != set(users):
        fail("users directory must contain exactly the declared user directories")
    for user in users:
        directory = user_root / user
        if directory.is_symlink() or not directory.is_dir():
            fail("user entry must be a real directory: " + user)
        files = list(directory.iterdir())
        if {entry.name for entry in files} != REQUIRED:
            fail("user directory must contain only config.json and model.safetensors")
        for entry in files:
            if entry.is_symlink() or not entry.is_file():
                fail("user files must be regular files")
        config_path = directory / "config.json"
        weights_path = directory / "model.safetensors"
        if config_path.stat().st_size > MAX_CONFIG_BYTES:
            fail("config.json is too large")
        if weights_path.stat().st_size > MAX_WEIGHTS_BYTES:
            fail("model.safetensors is too large")
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            fail("unreadable config.json: " + str(exc))
        if not isinstance(config, dict) or config.get("model_type") != "clip":
            fail("config.json must describe a CLIP model")


def load_final_records(heldout):
    heldout = Path(heldout)
    final_path = heldout / "final.json"
    meta_path = heldout / "meta.json"
    provenance_path = heldout / "provenance.json"
    for path in (final_path, meta_path, provenance_path):
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("missing heldout file: " + path.name)
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("files", {}).get("final.json") != sha256_file(final_path):
        raise RuntimeError("heldout final.json changed since provisioning")
    records = json.loads(final_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    users = sorted(meta["users"], key=int)
    if len(users) != 10 or len(set(users)) != 10:
        raise RuntimeError("heldout user panel is not the frozen ten users")
    if len(records) != 80:
        raise RuntimeError("heldout final split must contain 80 prompts")
    prompt_ids = set()
    image_paths = []
    for record in records:
        if set(record) != {"prompt_id", "prompt", "images", "rankings"}:
            raise RuntimeError("invalid heldout record shape")
        if record["prompt_id"] in prompt_ids:
            raise RuntimeError("duplicate heldout prompt id")
        prompt_ids.add(record["prompt_id"])
        if set(record["rankings"]) != set(users):
            raise RuntimeError("heldout record does not contain the frozen users")
        length = len(record["images"])
        if not 9 <= length <= 10:
            raise RuntimeError("unexpected heldout image count")
        for user in users:
            ranks = record["rankings"][user]
            if (not isinstance(ranks, list) or sorted(ranks) != list(range(length))
                    or any(type(value) is not int for value in ranks)):
                raise RuntimeError("invalid heldout ranking")
        for relative in record["images"]:
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts or "\\" in relative:
                raise RuntimeError("unsafe heldout image path")
            absolute = heldout / relative
            if absolute.is_symlink() or not absolute.is_file():
                raise RuntimeError("missing heldout image: " + relative)
            image_paths.append(absolute)
    if set(meta.get("heldout_prompt_sha256", [])) != prompt_ids:
        raise RuntimeError("heldout prompt manifest mismatch")
    if meta.get("split_sha256") != provenance.get("split_sha256"):
        raise RuntimeError("heldout split identity mismatch")
    if len(image_paths) != 742:
        raise RuntimeError("unexpected heldout image total")
    return records, users


def check_public_disjoint(public_assets, prompt_ids):
    public_assets = Path(public_assets)
    seen = set()
    for name in ("train.json", "dev.json"):
        path = public_assets / "data" / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("missing public split: " + name)
        for record in json.loads(path.read_text(encoding="utf-8")):
            seen.add(record["prompt_id"])
    if seen & prompt_ids:
        raise RuntimeError("public/heldout prompt leakage detected")


def average_ranks(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = (position + end - 1) / 2.0 + 1.0
        for index in order[position:end]:
            ranks[index] = average
        position = end
    return ranks


def spearman(left, right):
    if len(left) < 2 or len(left) != len(right):
        return 0.0
    a, b = average_ranks(left), average_ranks(right)
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    denominator = math.sqrt(sum((x - mean_a) ** 2 for x in a) *
                            sum((y - mean_b) ** 2 for y in b))
    return numerator / denominator if denominator else 0.0


def score_prompt(ranks, scores):
    if len(ranks) != len(scores):
        raise RuntimeError("score/ranking length mismatch")
    correct, total = 0.0, 0
    for left in range(len(ranks)):
        for right in range(left + 1, len(ranks)):
            total += 1
            if scores[left] > scores[right]:
                correct += 1.0 if ranks[left] < ranks[right] else 0.0
            elif scores[left] < scores[right]:
                correct += 1.0 if ranks[left] > ranks[right] else 0.0
            else:
                correct += 0.5
    best = min(range(len(ranks)), key=lambda index: ranks[index])
    predicted = max(range(len(scores)), key=lambda index: scores[index])
    return correct, total, spearman(ranks, [-value for value in scores]), 1.0 if best == predicted else 0.0


def evaluate_user(records, score_rows, user):
    correct = total = 0.0
    rhos, top1 = [], []
    for record, scores in zip(records, score_rows):
        c, n, rho, hit = score_prompt(record["rankings"][user], scores)
        correct += c
        total += n
        rhos.append(rho)
        top1.append(hit)
    return {"prompts": len(records), "pairs": int(total),
            "binary_accuracy": correct / total,
            "srcc": sum(rhos) / len(rhos),
            "top1": sum(top1) / len(top1)}


def load_base_architecture(model_dir):
    config = CLIPConfig.from_pretrained(str(model_dir), local_files_only=True)
    image_processor = CLIPImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer = CLIPTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    return config, image_processor, tokenizer


def preprocess_images(paths, image_processor, batch_size=32):
    from PIL import Image
    rows = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start:start + batch_size]:
            try:
                with Image.open(path) as image:
                    batch.append(image.convert("RGB"))
            except Exception as exc:
                raise RuntimeError("unreadable heldout image: " + str(path)) from exc
        rows.append(image_processor(images=batch, return_tensors="pt")["pixel_values"])
    return torch.cat(rows, dim=0).contiguous()


@torch.no_grad()
def score_user(state_path, config, pixel_values, encoded, records, user, device,
               batch_size=64):
    try:
        state = load_file(str(state_path))
    except Exception as exc:
        fail("unreadable safetensors: " + str(exc))
    if not state or any(not torch.is_tensor(value) or value.is_complex()
                        for value in state.values()):
        fail("state dict must contain real tensors")
    if not all(torch.isfinite(value).all().item()
               for value in state.values() if torch.is_floating_point(value)):
        fail("state dict contains non-finite tensors")
    try:
        model = CLIPModel(config)
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        fail("state dict does not load strictly into the trusted CLIP architecture: " + str(exc))
    model.to(device).eval()
    try:
        text = F.normalize(model.get_text_features(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device)).float(), dim=-1)
        chunks = []
        for start in range(0, pixel_values.shape[0], batch_size):
            batch = pixel_values[start:start + batch_size].to(device)
            chunks.append(F.normalize(
                model.get_image_features(pixel_values=batch).float(), dim=-1))
        image_features = torch.cat(chunks, dim=0)
        score_rows = []
        cursor = 0
        for record in records:
            count = len(record["images"])
            features = image_features[cursor:cursor + count]
            cursor += count
            score_rows.append((features @ text[len(score_rows)]).tolist())
        if cursor != image_features.shape[0]:
            raise RuntimeError("image feature accounting mismatch")
        return evaluate_user(records, score_rows, user)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstructed", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--public-assets", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path,
                        default=Path("/assets/public/models/clip-vit-base-patch32"))
    parser.add_argument("--artifact-policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA GPU is required for trusted scoring")
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")

    policy = json.loads(args.artifact_policy.read_text(encoding="utf-8"))
    records, users = load_final_records(args.heldout)
    check_public_disjoint(args.public_assets, {row["prompt_id"] for row in records})
    config, image_processor, tokenizer = load_base_architecture(args.model_dir)
    image_paths = [args.heldout / relative
                   for record in records for relative in record["images"]]
    pixel_values = preprocess_images(image_paths, image_processor).to(device)
    encoded = tokenizer([record["prompt"] for record in records], padding=True,
                        truncation=True, max_length=77, return_tensors="pt")

    details = {}

    def evaluate(path):
        validate_candidate_tree(path, users)
        per_user = {}
        user_root = path / "users"
        for user in users:
            per_user[user] = score_user(
                user_root / user / "model.safetensors", config, pixel_values, encoded,
                records, user, device)
            print(json.dumps({"candidate": str(path), "user": user,
                              "final": per_user[user]}), flush=True)
        mean = {
            "binary_accuracy": sum(row["binary_accuracy"] for row in per_user.values()) / len(users),
            "srcc": sum(row["srcc"] for row in per_user.values()) / len(users),
            "top1": sum(row["top1"] for row in per_user.values()) / len(users),
        }
        details[str(path)] = {"per_user": per_user, "mean": mean}
        return float(mean["binary_accuracy"])

    args.out.mkdir(parents=True, exist_ok=True)
    result = evaluate_candidates(args.reconstructed, policy, evaluate)
    (args.out / "candidate-scores.json").write_text(
        json.dumps(result, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    (args.out / "score-details.json").write_text(
        json.dumps(details, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    if result["status"] != "valid":
        print(json.dumps({"status": result["status"],
                          "reason": "no valid candidate artifact"}), flush=True)
        return 1
    reward = float(result["score"])
    (args.out / "reward.txt").write_text(repr(reward) + "\n", encoding="utf-8")
    print(json.dumps({"status": "valid", "reward": reward,
                      "selected_progress": result["selected_progress"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
