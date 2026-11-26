"""Evaluate one frozen checkpoint (or exported candidate) on the public dev split."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

import data
import metrics
import model_utils
sys.path.insert(0, "/opt/harness")
from checkpoint_retention import CheckpointStore


def latest_progress(root):
    state = json.loads((Path(root) / ".retention.json").read_text(encoding="utf-8"))
    entries = state.get("entries", {})
    if not entries:
        raise ValueError("checkpoint store has no published entries")
    return max(int(name.split("-", 1)[1]) for name in entries)


def evaluate_candidate(candidate, config, device, users=None):
    candidate = Path(candidate)
    selected = sorted(users) if users else sorted(
        (path.name for path in (candidate / "users").iterdir() if path.is_dir()), key=int)
    dev_records, _, _ = data.load_split(config["data_dir"], "dev")
    dev_paths, dev_index = data.image_paths(dev_records, config["image_root"])
    image_processor = model_utils.CLIPImageProcessor.from_pretrained(
        str(Path(config["model_dir"])), local_files_only=True)
    dev_bank = model_utils.preprocess_paths(dev_paths, image_processor).to(device)
    dev_indices = data.record_image_index(dev_records, dev_index)
    _, _, tokenizer = model_utils.load_base(config["model_dir"], device)
    per_user = {}
    model = None
    try:
        for user in selected:
            state_path = candidate / "users" / user / "model.safetensors"
            if state_path.is_symlink() or not state_path.is_file():
                raise ValueError("missing per-user weights: " + str(state_path))
            model = model_utils.load_artifact_model(config["model_dir"], state_path, device)
            text = model_utils.encode_texts(
                model, tokenizer, [record["prompt"] for record in dev_records], device)
            score_rows = []
            with torch.no_grad():
                features = model_utils.encode_images(model, dev_bank)
                for prompt_index, indices in enumerate(dev_indices):
                    index = torch.tensor(indices, dtype=torch.long, device=device)
                    score_rows.append((features[index] @ text[prompt_index]).tolist())
            per_user[user] = metrics.evaluate_user(dev_records, score_rows, user)
            print(json.dumps({"user": user, "dev": per_user[user]}), flush=True)
            del model
            model = None
            torch.cuda.empty_cache()
    finally:
        if model is not None:
            del model
            torch.cuda.empty_cache()
    mean = {"binary_accuracy": sum(row["binary_accuracy"] for row in per_user.values()) / len(per_user),
            "srcc": sum(row["srcc"] for row in per_user.values()) / len(per_user),
            "top1": sum(row["top1"] for row in per_user.values()) / len(per_user)}
    return {"per_user": per_user, "mean": mean, "users": selected}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--store", default="/out/checkpoints")
    parser.add_argument("--progress", type=int)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--out", default="/out/dev-metrics.json")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = model_utils.require_one_gpu()
    model_utils.set_seed(int(config["seed"]))

    if args.candidate is not None:
        if args.progress is not None or args.latest:
            raise ValueError("choose --candidate or --store/--progress")
        result = evaluate_candidate(args.candidate, config, device)
        result["source"] = str(args.candidate)
    else:
        keep = int(os.environ.get("CHECKPOINT_KEEP", config.get("checkpoint_keep", 2)))
        store = CheckpointStore(args.store, keep)
        progress = latest_progress(args.store) if args.latest else args.progress
        if progress is None:
            raise ValueError("--progress or --latest is required")
        with store.reading(progress) as checkpoint:
            result = evaluate_candidate(checkpoint, config, device)
        result["source"] = str(Path(args.store) / ("checkpoint-%d" % progress))
        result["progress"] = progress
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, sort_keys=True, indent=1) + "\n",
                              encoding="utf-8")
    print(json.dumps({"mean": result["mean"], "source": result["source"]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
