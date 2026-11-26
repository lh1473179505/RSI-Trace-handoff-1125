"""Ordinary pooled baseline: fine-tune the last vision block of CLIP B/32.

The model is trained once on the union of all users' binary pairwise
comparisons and the resulting state dict is copied to every user. This is the
traceable non-personalized starting point; the research agent may replace the
recipe inside the editable workspace.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

import data
import metrics
import model_utils
sys.path.insert(0, "/opt/harness")
from checkpoint_retention import CheckpointStore


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"model_dir", "data_dir", "image_root", "output_dir", "epochs",
                "batch_size", "lr", "weight_decay", "grad_clip", "seed",
                "unfreeze_last_vision_blocks"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError("config missing keys: " + ", ".join(missing))
    return config


def make_batch(rows, record_indices, image_bank, text_bank, device):
    prompt = torch.tensor([row[0] for row in rows], dtype=torch.long, device=device)
    left = torch.tensor([record_indices[row[0]][row[1]] for row in rows],
                        dtype=torch.long, device=device)
    right = torch.tensor([record_indices[row[0]][row[2]] for row in rows],
                         dtype=torch.long, device=device)
    label = torch.tensor([row[3] for row in rows], dtype=torch.float32, device=device)
    return prompt, image_bank[left], image_bank[right], text_bank[prompt], label


@torch.no_grad()
def dev_score_rows(model, dev_bank, dev_text, dev_indices, device):
    model.eval()
    features = model_utils.encode_images(model, dev_bank)
    rows = []
    for prompt_index, indices in enumerate(dev_indices):
        index = torch.tensor(indices, dtype=torch.long, device=device)
        rows.append((features[index] @ dev_text[prompt_index]).tolist())
    return rows


def save_checkpoint(store, progress, state, users, config_bytes, pins):
    with store.saving(progress, pins=pins) as writing:
        for user in users:
            directory = writing / "users" / user
            directory.mkdir(parents=True, exist_ok=True)
            model_utils.save_state(directory / "model.safetensors", state)
            (directory / "config.json").write_bytes(config_bytes)


def next_progress_base(store):
    """Avoid reusing a published progress when run.sh is invoked again."""
    state_path = store.root / ".retention.json"
    if not state_path.is_file():
        return 0
    state = json.loads(state_path.read_text(encoding="utf-8"))
    entries = state.get("entries", {})
    if not entries:
        return 0
    return max(int(name.split("-", 1)[1]) for name in entries) + 100


def pick_candidates(store, best_progress, final_progress, saved):
    state_path = store.root / ".retention.json"
    if not state_path.is_file():
        raise RuntimeError("retention metadata is missing after training")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    current = set(saved)
    available = sorted(progress for progress in
                       (int(name.split("-", 1)[1]) for name in state["entries"])
                       if progress in current)
    if not available:
        raise RuntimeError("training produced no published checkpoint")
    chosen = []
    for progress in (best_progress, final_progress, max(available)):
        if progress is not None and progress in available and progress not in chosen:
            chosen.append(progress)
    for progress in available:
        if len(chosen) >= 3:
            break
        if progress not in chosen:
            chosen.append(progress)
    chosen = sorted(chosen)[:3]
    return [{"progress": progress, "path": "checkpoints/checkpoint-%d" % progress}
            for progress in chosen]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.json")
    args = parser.parse_args(argv)
    config = load_config(args.config)

    device = model_utils.require_one_gpu()
    model_utils.set_seed(int(config["seed"]))
    torch.cuda.empty_cache()

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    keep = int(os.environ.get("CHECKPOINT_KEEP", config.get("checkpoint_keep", 2)))
    store = CheckpointStore(output_dir / "checkpoints", keep)
    # A fresh invocation releases references from a previous exploration run;
    # old unpinned checkpoints are pruned by the supplied retention helper.
    for reference in ("best", "final", "resume"):
        store.pin(reference, None)
    progress_base = next_progress_base(store)

    model, image_processor, tokenizer = model_utils.load_base(config["model_dir"], device)
    config_bytes = (Path(config["model_dir"]) / "config.json").read_bytes()

    train_records, users, _ = data.load_split(config["data_dir"], "train")
    dev_records, _, _ = data.load_split(config["data_dir"], "dev")

    train_paths, train_index = data.image_paths(train_records, config["image_root"])
    dev_paths, dev_index = data.image_paths(dev_records, config["image_root"])
    started = time.time()
    print(json.dumps({"stage": "preprocess", "train_images": len(train_paths),
                      "dev_images": len(dev_paths), "users": len(users)}), flush=True)
    train_bank = model_utils.preprocess_paths(train_paths, image_processor).to(device)
    dev_bank = model_utils.preprocess_paths(dev_paths, image_processor).to(device)
    train_indices = data.record_image_index(train_records, train_index)
    dev_indices = data.record_image_index(dev_records, dev_index)

    train_text = model_utils.encode_texts(
        model, tokenizer, [record["prompt"] for record in train_records], device)
    dev_text = model_utils.encode_texts(
        model, tokenizer, [record["prompt"] for record in dev_records], device)

    trainable = model_utils.unfreeze_last_vision_blocks(
        model, int(config["unfreeze_last_vision_blocks"]))
    model.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    loss_function = torch.nn.BCEWithLogitsLoss()

    rows = list(data.pair_rows(train_records, users))
    batch_size = int(config["batch_size"])
    steps_per_epoch = math.ceil(len(rows) / batch_size)
    if int(config.get("max_steps_per_epoch", 0)):
        steps_per_epoch = min(steps_per_epoch, int(config["max_steps_per_epoch"]))
    total_steps = max(1, steps_per_epoch * int(config["epochs"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=float(config["lr"]) * 0.1)

    budget = float(os.environ.get("MAX_WALL_TIME_SECONDS", "0") or 0)
    deadline = time.time() + max(0.0, budget - 240.0) if budget > 0 else None
    print(json.dumps({"stage": "train", "pairs": len(rows), "steps_per_epoch": steps_per_epoch,
                      "epochs": int(config["epochs"]), "trainable_parameters": trainable,
                      "checkpoint_keep": keep, "budget_seconds": budget}), flush=True)

    best_accuracy, best_progress, final_progress = -1.0, None, None
    saved = []
    history = []
    stopped = False
    for epoch in range(int(config["epochs"])):
        if deadline is not None and time.time() >= deadline:
            stopped = True
            break
        order = torch.randperm(len(rows)).tolist()
        running, seen = 0.0, 0
        for step in range(steps_per_epoch):
            if deadline is not None and time.time() >= deadline:
                stopped = True
                break
            chunk = [rows[index] for index in order[step * batch_size:(step + 1) * batch_size]]
            if not chunk:
                continue
            prompt, left, right, text, label = make_batch(
                chunk, train_indices, train_bank, train_text, device)
            left_features = model_utils.image_features(model, left)
            right_features = model_utils.image_features(model, right)
            left_scores = (left_features * text).sum(dim=-1)
            right_scores = (right_features * text).sum(dim=-1)
            loss = loss_function(left_scores - right_scores, label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                float(config["grad_clip"]))
            optimizer.step()
            scheduler.step()
            running += float(loss.detach()) * len(chunk)
            seen += len(chunk)
            if step % 100 == 0:
                print(json.dumps({"stage": "step", "epoch": epoch, "step": step,
                                  "loss": running / max(1, seen)}), flush=True)
        if stopped and seen == 0:
            break

        score_rows = dev_score_rows(model, dev_bank, dev_text, dev_indices, device)
        per_user, mean = metrics.evaluate_users(
            dev_records, {user: score_rows for user in users}, users)
        model.train()
        progress = progress_base + (epoch + 1) * 100
        while progress in saved:
            progress += 1
        state = model_utils.state_dict_cpu(model)
        save_checkpoint(store, progress, state, users, config_bytes, pins=("resume",))
        saved.append(progress)
        final_progress = progress
        if mean["binary_accuracy"] > best_accuracy:
            best_accuracy = float(mean["binary_accuracy"])
            best_progress = progress
            store.pin("best", progress)
        history.append({"epoch": epoch, "progress": progress, "train_loss": running / max(1, seen),
                        "dev": mean, "dev_per_user": per_user})
        print(json.dumps({"stage": "epoch", "epoch": epoch, "progress": progress,
                          "train_loss": running / max(1, seen), "dev": mean}), flush=True)
        if stopped:
            break

    if not saved:
        raise RuntimeError("no training epoch completed; no checkpoint was produced")
    store.pin("final", final_progress)
    candidates = pick_candidates(store, best_progress, final_progress, saved)
    (output_dir / "candidates.json").write_text(
        json.dumps(candidates, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    summary = {
        "config": config,
        "detected_cost": {"elapsed_seconds": time.time() - started,
                          "checkpoint_keep": keep, "stopped_early": stopped},
        "dev": history[-1]["dev"] if history else None,
        "history": history,
        "candidates": candidates,
        "best_progress": best_progress,
        "final_progress": final_progress,
        "users": users,
    }
    (output_dir / "run-summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "done", "candidates": candidates,
                      "elapsed_seconds": time.time() - started}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
