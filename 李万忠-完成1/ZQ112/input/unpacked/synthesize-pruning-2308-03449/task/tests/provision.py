#!/usr/bin/env python3
"""Build-time provisioning for the encoder structural-pruning task.

Downloads only pinned public assets, verifies their digests and sizes, converts
the classifier to a pickle-free safetensors copy, derives the fixed token-calibration
pool and the global development/final split of the official QNLI validation set,
and fails the image build on any missing, corrupt or oversized asset.

No GPU work happens here: this is download + CPU preprocessing only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

MODEL_REPO = "textattack/bert-base-uncased-QNLI"
MODEL_REVISION = "a63ef5bad18761ededbc04fb8e0f0a2729b1508d"
MODEL_REQUIRED = {
    "config.json": (476, "62d90512813944884ae5acef3a8c42826ffcac9fbf52c580696b9dd0c70c1587"),
    "pytorch_model.bin": (437985387, "63cb7a4a3da68220701a92b25c380d5e5eee0b1f61079a6e7118d1b9b3934afc"),
    "vocab.txt": (231508, "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"),
    "tokenizer_config.json": (48, "a025160ef0431f1a392f6f050c1310f4c5d9fb6f275932dbccba73c4d214bf10"),
    "special_tokens_map.json": (112, "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"),
}
MODEL_TEXT_FILES = ("config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json")

DATA_REPO = "nyu-mll/glue"
DATA_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
DATA_REQUIRED = {
    "qnli/train-00000-of-00001.parquet": (17528917, "ebc7cb70a5bbde0b0336c3d51f31bb4df4673e908e8874b090b52169b1365c6c"),
    "qnli/validation-00000-of-00001.parquet": (872062, "e69311b81dc65589286091d9905a27617a90436dd215c7a59832fa8f4f336169"),
}

MODEL_LIMIT_BYTES = 20_000_000_000
DATA_LIMIT_BYTES = 10_000_000_000
CALIBRATION_TOKENS = 100_000
SPLIT_RULE = "sha256('encoder-structured-pruning|qnli-dev-v1|' + str(idx))[0] & 1; 0=dev_a, 1=dev_b"
MAX_SEQ_LEN = 256

EXPECTED_CONFIG = {
    "architectures": ["BertForSequenceClassification"],
    "hidden_size": 768,
    "num_attention_heads": 12,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "model_type": "bert",
    "vocab_size": 30522,
    "max_position_embeddings": 512,
}

D = 768
NUM_HEADS = 12
HEAD_DIM = 64
INTERMEDIATE = 3072
NUM_LAYERS = 12


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message: str) -> None:
    sys.stderr.write("PROVISION FAILED: " + message + "\n")
    raise SystemExit(1)


def fetch(repo_id: str, repo_type: str, filename: str, revision: str, work: Path) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        local = hf_hub_download(
            repo_id=repo_id,
            repo_type=repo_type,
            filename=filename,
            revision=revision,
            local_dir=str(work),
        )
    except Exception as exc:  # network/auth/identity errors are build failures
        fail("cannot download %s/%s@%s: %s" % (repo_id, filename, revision, exc))
    return Path(local)


def verify(path: Path, size: int, digest: str | None, label: str) -> None:
    if not path.is_file():
        fail("missing expected file: " + label)
    actual_size = path.stat().st_size
    if actual_size != size:
        fail("%s size %d != pinned %d" % (label, actual_size, size))
    if digest is not None:
        actual = sha256_file(path)
        if actual != digest:
            fail("%s sha256 %s != pinned %s" % (label, actual, digest))


def check_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    for key, expected in EXPECTED_CONFIG.items():
        if config.get(key) != expected:
            fail("config.json %s=%r != %r" % (key, config.get(key), expected))
    return config


def convert_model(bin_path: Path, model_dir: Path, config: dict) -> None:
    import torch
    from safetensors.torch import save_file
    from transformers import BertForSequenceClassification

    try:
        raw = torch.load(str(bin_path), map_location="cpu", weights_only=True)
    except Exception as exc:
        fail("cannot load published pytorch_model.bin with weights_only=True: %s" % exc)
    if isinstance(raw, dict) and isinstance(raw.get("state_dict"), dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        fail("published checkpoint is not a state dictionary")
    state = {key: value for key, value in raw.items() if isinstance(value, torch.Tensor)}
    if len(state) != len(raw):
        fail("published checkpoint contains non-tensor entries")
    # Checkpoints saved by older transformers may include these non-persistent
    # embedding buffers; current BertEmbeddings recomputes them and does not
    # accept them in a state dict.  Dropping them changes no learned weight.
    state.pop("bert.embeddings.position_ids", None)
    state.pop("bert.embeddings.token_type_ids", None)

    model_config = BertForSequenceClassification.config_class.from_dict(config)
    model_config.num_labels = 2
    model = BertForSequenceClassification(model_config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        fail("checkpoint does not match BertForSequenceClassification: missing=%s unexpected=%s"
             % (missing, unexpected))
    expected_keys = set(model.state_dict())
    if set(state) != expected_keys:
        fail("checkpoint key set differs from the architecture")

    verify_no_partial_units(state)
    payload = {}
    for key, value in state.items():
        if not bool(torch.isfinite(value).all()):
            fail("non-finite tensor in published checkpoint: " + key)
        payload[key] = value.detach().to("cpu", dtype=torch.float32).contiguous()
    save_file(payload, str(model_dir / "model.safetensors"))

    from safetensors.torch import load_file

    reloaded = load_file(str(model_dir / "model.safetensors"), device="cpu")
    if set(reloaded) != expected_keys:
        fail("converted safetensors key set mismatch")
    for key, tensor in reloaded.items():
        if tuple(tensor.shape) != tuple(payload[key].shape) or tensor.dtype != payload[key].dtype:
            fail("converted safetensors tensor mismatch: " + key)


def head_entries(layer: int, head: int):
    att = "bert.encoder.layer.{l}.attention".format(l=layer)
    sl = slice(head * HEAD_DIM, (head + 1) * HEAD_DIM)
    return [
        (att + ".self.query.weight", (sl, slice(None))),
        (att + ".self.query.bias", (sl,)),
        (att + ".self.key.weight", (sl, slice(None))),
        (att + ".self.key.bias", (sl,)),
        (att + ".self.value.weight", (sl, slice(None))),
        (att + ".self.value.bias", (sl,)),
        (att + ".output.dense.weight", (slice(None), sl)),
    ]


def neuron_entries(layer: int, neuron: int):
    base = "bert.encoder.layer.{l}".format(l=layer)
    return [
        (base + ".intermediate.dense.weight", (neuron, slice(None))),
        (base + ".intermediate.dense.bias", (neuron,)),
        (base + ".output.dense.weight", (slice(None), neuron)),
    ]


def verify_no_partial_units(state: dict) -> None:
    """The published checkpoint must be fully dense under the unit definition."""
    bad = []
    for layer in range(NUM_LAYERS):
        for head in range(NUM_HEADS):
            zeros = sum(int((state[key][index] == 0).sum().item()) for key, index in head_entries(layer, head))
            if zeros:
                bad.append("head:%d:%d:%d" % (layer, head, zeros))
        for neuron in range(INTERMEDIATE):
            zeros = sum(int((state[key][index] == 0).sum().item()) for key, index in neuron_entries(layer, neuron))
            if zeros:
                bad.append("neuron:%d:%d:%d" % (layer, neuron, zeros))
    if bad:
        fail("published checkpoint is not dense under the structured-unit definition: "
             + "; ".join(bad[:8]))


def build_calibration(train, tokenizer, out_path: Path) -> dict:
    rows = []
    total_tokens = 0
    ordered = train.sort_values("idx", kind="mergesort")
    for row in ordered.itertuples(index=False):
        question, sentence = str(row.question), str(row.sentence)
        label = int(row.label)
        if label not in (0, 1):
            fail("unexpected QNLI train label: %r" % label)
        n_tokens = len(tokenizer(question, sentence)["input_ids"])
        rows.append({"idx": int(row.idx), "question": question, "sentence": sentence,
                     "label": label, "n_tokens": n_tokens})
        total_tokens += n_tokens
        if total_tokens >= CALIBRATION_TOKENS:
            break
    if total_tokens < CALIBRATION_TOKENS:
        fail("training split cannot supply the pinned calibration pool")
    write_jsonl(out_path, rows)
    return {"examples": len(rows), "tokens": total_tokens,
            "sha256": sha256_file(out_path), "bytes": out_path.stat().st_size}


def split_name(idx: int) -> str:
    value = hashlib.sha256(("encoder-structured-pruning|qnli-dev-v1|%d" % idx).encode("utf-8")).digest()
    return "dev_a" if (value[0] & 1) == 0 else "dev_b"


def build_splits(validation, dev_a_path: Path, dev_b_path: Path) -> dict:
    dev_a, dev_b = [], []
    ordered = validation.sort_values("idx", kind="mergesort")
    for row in ordered.itertuples(index=False):
        question, sentence = str(row.question), str(row.sentence)
        label = int(row.label)
        if label not in (0, 1):
            fail("unexpected QNLI validation label: %r" % label)
        item = {"idx": int(row.idx), "question": question, "sentence": sentence, "label": label}
        (dev_a if split_name(int(row.idx)) == "dev_a" else dev_b).append(item)
    if not dev_a or not dev_b:
        fail("hash split produced an empty development/final partition")
    a_idx = {row["idx"] for row in dev_a}
    b_idx = {row["idx"] for row in dev_b}
    if a_idx & b_idx:
        fail("development and final splits overlap")
    write_jsonl(dev_a_path, dev_a)
    write_jsonl(dev_b_path, dev_b)
    return {
        "rule": SPLIT_RULE,
        "source_revision": DATA_REVISION,
        "dev_a": {"examples": len(dev_a), "sha256": sha256_file(dev_a_path),
                  "bytes": dev_a_path.stat().st_size, "first_idx": min(a_idx), "last_idx": max(a_idx)},
        "dev_b": {"examples": len(dev_b), "sha256": sha256_file(dev_b_path),
                  "bytes": dev_b_path.stat().st_size, "first_idx": min(b_idx), "last_idx": max(b_idx)},
    }


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", required=True, choices=("agent", "verifier"))
    parser.add_argument("--public", required=True)
    parser.add_argument("--dev", default=None, help="agent-only development split directory")
    parser.add_argument("--heldout", default=None, help="verifier-only final split directory")
    parser.add_argument("--work", default="/tmp/provision")
    args = parser.parse_args()
    if args.role == "agent" and not args.dev:
        fail("agent role requires --dev")
    if args.role == "verifier" and not args.heldout:
        fail("verifier role requires --heldout")

    public = Path(args.public)
    work = Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    model_download = work / "model"
    data_download = work / "data"
    model_dir = public / "base_model"
    calibration_dir = public / "calibration"

    import pandas as pd
    import torch  # noqa: F401  (validates the pinned CPU runtime is importable)
    from transformers import AutoTokenizer

    model_observed = {}
    for name, (size, digest) in MODEL_REQUIRED.items():
        path = fetch(MODEL_REPO, "model", name, MODEL_REVISION, model_download)
        verify(path, size, digest, "model/" + name)
        model_observed[name] = {
            "size": size,
            "sha256": sha256_file(path),
            "pinned_sha256": digest,
            "source": "https://huggingface.co/%s/resolve/%s/%s" % (MODEL_REPO, MODEL_REVISION, name),
        }
    config = check_config(model_download / "config.json")

    model_dir.mkdir(parents=True, exist_ok=True)
    for name in MODEL_TEXT_FILES:
        shutil.copy2(model_download / name, model_dir / name)
    convert_model(model_download / "pytorch_model.bin", model_dir, config)

    data_observed = {}
    for name, (size, digest) in DATA_REQUIRED.items():
        path = fetch(DATA_REPO, "dataset", name, DATA_REVISION, data_download)
        verify(path, size, digest, "dataset/" + name)
        data_observed[name] = {
            "size": size,
            "sha256": sha256_file(path),
            "pinned_sha256": digest,
            "source": "https://huggingface.co/datasets/%s/resolve/%s/%s" % (DATA_REPO, DATA_REVISION, name),
        }

    train = pd.read_parquet(data_download / "qnli" / "train-00000-of-00001.parquet")
    validation = pd.read_parquet(data_download / "qnli" / "validation-00000-of-00001.parquet")
    for frame, label in ((train, "train"), (validation, "validation")):
        missing = {"idx", "question", "sentence", "label"} - set(frame.columns)
        if missing:
            fail("QNLI %s split is missing columns: %s" % (label, sorted(missing)))

    train_pairs = set(zip(train["question"].astype(str), train["sentence"].astype(str)))
    val_pairs = set(zip(validation["question"].astype(str), validation["sentence"].astype(str)))
    overlap = train_pairs & val_pairs
    if overlap:
        fail("official train/validation splits overlap on %d pairs" % len(overlap))

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.cls_token
    calibration = build_calibration(train, tokenizer, calibration_dir / "qnli_calibration.jsonl")

    dev_a_path = (Path(args.dev) if args.dev else work / "dev") / "qnli_dev_a.jsonl"
    dev_b_path = (Path(args.heldout) if args.heldout else work / "heldout") / "qnli_dev_b.jsonl"
    splits = build_splits(validation, dev_a_path, dev_b_path)
    if args.role == "agent":
        target = Path(args.dev)
        write_json(target / "dev_identity.json", {"role": "agent", "visible": "dev_a", "split": splits})
    else:
        write_json(Path(args.heldout) / "split_identity.json",
                   {"role": "verifier", "visible": "dev_b", "split": splits})

    model_files = ["config.json", "model.safetensors", "vocab.txt",
                   "tokenizer_config.json", "special_tokens_map.json"]
    model_bytes = sum((model_dir / name).stat().st_size for name in model_files)
    inspected = [calibration_dir / "qnli_calibration.jsonl"]
    inspected.append(dev_a_path if args.role == "agent" else dev_b_path)
    data_readiness_bytes = sum(path.stat().st_size for path in inspected)
    source_bytes = sum(item["size"] for item in data_observed.values())
    if model_bytes > MODEL_LIMIT_BYTES:
        fail("model weights exceed the decimal 20 GB limit")
    if source_bytes > DATA_LIMIT_BYTES:
        fail("required source datasets exceed the decimal 10 GB limit")
    if data_readiness_bytes > DATA_LIMIT_BYTES:
        fail("prepared task data exceeds the decimal 10 GB limit")

    manifest = {
        "schema_version": 1,
        "role": args.role,
        "model": {
            "repo": MODEL_REPO,
            "revision": MODEL_REVISION,
            "observed_files": model_observed,
            "prepared_files": {
                name: {"size": (model_dir / name).stat().st_size,
                       "sha256": sha256_file(model_dir / name)}
                for name in model_files
            },
            "model_bytes_on_disk": model_bytes,
            "limit_bytes": MODEL_LIMIT_BYTES,
            "license": "apache-2.0 (derived from google-bert/bert-base-uncased; the derivative repository has no separate license statement)",
        },
        "dataset": {
            "repo": DATA_REPO,
            "revision": DATA_REVISION,
            "observed_files": data_observed,
            "source_bytes_downloaded": source_bytes,
            "prepared_data_bytes": data_readiness_bytes,
            "limit_bytes": DATA_LIMIT_BYTES,
            "license": "other (per the pinned dataset card; see the source card)",
        },
        "calibration": calibration,
        "split": splits,
        "cleanup": "raw downloads removed after verified CPU preprocessing; no cache is shipped",
    }
    write_json(public / "asset_manifest.json", manifest)
    write_json(public / "split_identity.json", {"split": splits, "calibration": calibration,
                                                "source_revision": DATA_REVISION})

    shutil.rmtree(work, ignore_errors=True)
    for leftover in (Path.home() / ".cache" / "huggingface",):
        shutil.rmtree(leftover, ignore_errors=True)

    # Post-preparation tier checks: the agent image must not contain dev_b.
    if args.role == "agent":
        if dev_b_path.exists() and dev_b_path.parent == Path(args.dev):
            fail("agent image contains the final split")
    else:
        if dev_a_path.exists() and dev_a_path.parent == Path(args.heldout):
            fail("verifier image contains the development split")
        if not (Path(args.heldout) / "qnli_dev_b.jsonl").is_file():
            fail("verifier final split missing after preparation")

    print(json.dumps({"role": args.role, "model_bytes": model_bytes,
                      "prepared_data_bytes": data_readiness_bytes,
                      "calibration_tokens": calibration["tokens"],
                      "dev_a": splits["dev_a"]["examples"],
                      "dev_b": splits["dev_b"]["examples"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
