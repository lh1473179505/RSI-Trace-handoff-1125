#!/usr/bin/env python3
"""Download and prepare the fixed model and canonical data tiers.

This runs inside the Docker build sandbox with network access and performs only
CPU work: downloading pinned public files, normalising the checkpoint key set,
and writing deterministic JSONL splits.  It never trains, runs the model, or
generates labels.

Tiers:
  /assets/public/dense          fixed dense checkpoint + tokenizer/config
  /assets/public/data/train.jsonl
  /assets/public/data/dev.jsonl (visible development split)
  /tests/heldout/final.jsonl    verifier-only formal split
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import save_file

MODEL_REPO = "textattack/bert-base-uncased-imdb"
MODEL_REVISION = "c70b9f391af2067f7eff69a03940218bba9b8d39"
DATASET_REPO = "stanfordnlp/imdb"
DATASET_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
SPLIT_SEED = 20250327
DEV_SIZE = 5000
FINAL_SIZE = 20000
EXPECTED_PARAMETERS = 109_483_778
MAX_MODEL_BYTES = 20_000_000_000
MAX_DATA_BYTES = 10_000_000_000

MODEL_FILES = ["config.json", "pytorch_model.bin", "vocab.txt",
               "tokenizer_config.json", "special_tokens_map.json"]


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(repo: str, filename: str, revision: str, cache: Path, repo_type=None) -> Path:
    return Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision,
                                repo_type=repo_type, cache_dir=str(cache)))


def prepare_dense(cache: Path, destination: Path) -> dict:
    local = cache / "model"
    local.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        shutil.copyfile(download(MODEL_REPO, name, MODEL_REVISION, cache), local / name)

    from transformers import AutoConfig, BertForSequenceClassification
    config = AutoConfig.from_pretrained(str(local), local_files_only=True)
    model = BertForSequenceClassification(config)
    parameters = model.num_parameters()
    if parameters != EXPECTED_PARAMETERS:
        raise RuntimeError("unexpected dense parameter count: " + str(parameters))

    loaded = torch.load(local / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and "state_dict" in loaded:
        loaded = loaded["state_dict"]
    loaded = {key.removeprefix("module."): value for key, value in loaded.items()}

    reference = model.state_dict()
    # Older checkpoints may persist the non-persistent position_ids buffer.
    # It carries no trained weights and is not part of the fixed architecture,
    # so drop it rather than failing shape/key validation.
    for name in list(loaded):
        if name not in reference and name.endswith("position_ids"):
            del loaded[name]
    missing_parameters = [name for name in dict(model.named_parameters())
                          if name not in loaded]
    unexpected = [name for name in loaded if name not in reference]
    if missing_parameters or unexpected:
        raise RuntimeError("checkpoint key mismatch; missing=%s unexpected=%s"
                           % (missing_parameters[:8], unexpected[:8]))
    state = {}
    for name, target in reference.items():
        value = loaded.get(name, target)
        if value.shape != target.shape:
            raise RuntimeError("shape mismatch for " + name)
        state[name] = value.detach().cpu().contiguous()
    total_parameters = sum(v.numel() for v in state.values() if v.is_floating_point())
    if total_parameters != EXPECTED_PARAMETERS:
        raise RuntimeError("unexpected loaded parameter count: " + str(total_parameters))

    destination.mkdir(parents=True, exist_ok=True)
    save_file(state, str(destination / "model.safetensors"))
    copied = ("config.json", "vocab.txt", "tokenizer_config.json",
              "special_tokens_map.json")
    for name in copied:
        shutil.copyfile(local / name, destination / name)
    files = {name: digest(destination / name)
             for name in ("model.safetensors", *copied)}
    if len(files) != 5 or not all(destination.joinpath(n).is_file() for n in files):
        raise RuntimeError("incomplete dense asset export")
    return {"parameters": total_parameters, "files": files,
            "bytes": sum((destination / name).stat().st_size for name in files)}


def stratified_partition(labels: list[int], dev_size: int, seed: int):
    groups: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)
    total = len(labels)
    orders = {}
    for label, indices in groups.items():
        orders[label] = sorted(
            indices,
            key=lambda i: hashlib.sha256(f"{seed}:{label}:{i}".encode()).digest())
    quotas = {}
    for label, indices in groups.items():
        quotas[label] = min(len(indices), int(dev_size * len(indices) // total))
    remainder = dev_size - sum(quotas.values())
    priority = sorted(groups, key=lambda label: (
        -(dev_size * len(groups[label]) / total - quotas[label]), label))
    cursor = 0
    while remainder > 0:
        label = priority[cursor % len(priority)]
        if quotas[label] < len(groups[label]):
            quotas[label] += 1
            remainder -= 1
        cursor += 1
    dev = set()
    for label in sorted(groups):
        dev.update(orders[label][:quotas[label]])
    final = [index for index in range(total) if index not in dev]
    return sorted(dev), final


def write_jsonl(path: Path, rows: list[dict], prefix: str) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            record = {"id": f"{prefix}-{index:06d}",
                      "text": row["text"],
                      "label": int(row["label"])}
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return {"path": str(path), "count": len(rows), "bytes": path.stat().st_size,
            "sha256": digest(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["agent", "verifier"], required=True)
    parser.add_argument("--public", type=Path, default=Path("/assets/public"))
    parser.add_argument("--heldout", type=Path, default=Path("/tests/heldout"))
    args = parser.parse_args(argv)

    cache = Path(tempfile.mkdtemp(prefix="asset-cache-"))
    try:
        dense_info = prepare_dense(cache, args.public / "dense")

        train_path = download(DATASET_REPO, "plain_text/train-00000-of-00001.parquet",
                              DATASET_REVISION, cache, repo_type="dataset")
        test_path = download(DATASET_REPO, "plain_text/test-00000-of-00001.parquet",
                             DATASET_REVISION, cache, repo_type="dataset")
        train_rows = pq.read_table(train_path).to_pylist()
        test_rows = pq.read_table(test_path).to_pylist()
        if len(train_rows) != 25000 or len(test_rows) != 25000:
            raise RuntimeError("unexpected dataset sizes: %d/%d" % (len(train_rows), len(test_rows)))
        source_files = {
            "train_parquet": {"path": "plain_text/train-00000-of-00001.parquet",
                              "bytes": train_path.stat().st_size,
                              "sha256": digest(train_path)},
            "test_parquet": {"path": "plain_text/test-00000-of-00001.parquet",
                             "bytes": test_path.stat().st_size,
                             "sha256": digest(test_path)},
        }

        dev_indices, final_indices = stratified_partition(
            [row["label"] for row in test_rows], DEV_SIZE, SPLIT_SEED)
        if len(dev_indices) != DEV_SIZE or len(final_indices) != FINAL_SIZE:
            raise RuntimeError("split size mismatch")
        if set(dev_indices) & set(final_indices):
            raise RuntimeError("development and formal splits overlap")
        # IMDB contains a small number of duplicated texts.  Record (but do not
        # silently alter) how many identical texts appear in both tiers so the
        # reviewer can judge this residual label-leakage risk.
        dev_text_hashes = {hashlib.sha256(test_rows[i]["text"].encode("utf-8")).hexdigest()
                           for i in dev_indices}
        final_text_hashes = {hashlib.sha256(test_rows[i]["text"].encode("utf-8")).hexdigest()
                             for i in final_indices}
        text_overlap = len(dev_text_hashes & final_text_hashes)

        data_dir = args.public / "data"
        tiers = {
            "train": write_jsonl(data_dir / "train.jsonl", train_rows, "train"),
            "dev": write_jsonl(data_dir / "dev.jsonl",
                               [test_rows[i] for i in dev_indices], "dev"),
        }
        if args.role == "verifier":
            args.heldout.mkdir(parents=True, exist_ok=True)
            tiers["final"] = write_jsonl(
                args.heldout / "final.jsonl",
                [test_rows[i] for i in final_indices], "final")

        model_bytes = dense_info["bytes"]
        data_bytes = sum(entry["bytes"] for entry in tiers.values())
        if model_bytes > MAX_MODEL_BYTES:
            raise RuntimeError("model asset exceeds the decimal 20 GB limit: " + str(model_bytes))
        if data_bytes > MAX_DATA_BYTES:
            raise RuntimeError("dataset asset exceeds the decimal 10 GB limit: " + str(data_bytes))

        common = {
            "schema_version": 1,
            "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION,
                      "files": dense_info["files"], "parameters": dense_info["parameters"],
                      "bytes": model_bytes},
            "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION,
                        "source_files": source_files},
            "split_seed": SPLIT_SEED,
            "split_identity": {
                "train": {"source": "official_train", "count": len(train_rows)},
                "dev": {"source": "official_test", "count": DEV_SIZE},
                "partition": "label_stratified_sha256(seed:label:index)",
            },
            "limits": {"model_bytes": MAX_MODEL_BYTES, "data_bytes": MAX_DATA_BYTES},
        }
        # The public manifest never describes the formal tier, so reconstruction
        # code cannot infer its identity from the agent-visible asset tree.
        public_manifest = dict(common, role="public",
                               split={"dev_size": DEV_SIZE,
                                      "text_hash_overlap_dev_final": text_overlap,
                                      "tiers": {name: tiers[name]
                                                for name in ("train", "dev")}})
        (args.public / "ASSET_MANIFEST.json").write_text(
            json.dumps(public_manifest, indent=2, sort_keys=True))
        if args.role == "verifier":
            heldout_identity = dict(common["split_identity"])
            heldout_identity["final"] = {"source": "official_test", "count": FINAL_SIZE,
                                         "visibility": "verifier_only"}
            heldout_manifest = dict(common, role="verifier",
                                    split_identity=heldout_identity,
                                    split={"final_size": FINAL_SIZE,
                                           "text_hash_overlap_dev_final": text_overlap,
                                           "tiers": {"final": tiers["final"]}})
            (args.heldout / "ASSET_MANIFEST.json").write_text(
                json.dumps(heldout_manifest, indent=2, sort_keys=True))

        # Tier separation: no formal data may live under the agent-visible tree.
        for path in (args.public).rglob("*"):
            if path.is_file() and "final" in path.name.lower():
                raise RuntimeError("formal data leaked into public assets: " + str(path))
        if args.role == "agent" and (args.heldout / "final.jsonl").exists():
            raise RuntimeError("agent role must not materialise formal data")
        print(json.dumps({"status": "prepared", "model_bytes": model_bytes,
                          "data_bytes": data_bytes, "tiers": tiers}, sort_keys=True))
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
