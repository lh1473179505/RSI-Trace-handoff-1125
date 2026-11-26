"""Download and verify the pinned task assets inside a Docker build stage.

CPU-only: downloads public model files and the public prompt lists, verifies
every byte against the pinned manifest, derives the canonical public split and
(for the verifier image) the held-out final stream, and fails the build on any
missing, corrupt, oversized or mismatched identity.

The identical script is used in the agent and verifier build contexts; the mode
argument decides whether the private prompt source and final split are needed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

import prompt_splits


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def sha256_file(path, chunk=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, size, sha256, label):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Missing required asset file: %s" % label)
    actual_size = path.stat().st_size
    if actual_size != size:
        raise RuntimeError("Size mismatch for %s: %d != %d"
                           % (label, actual_size, size))
    actual_hash = sha256_file(path)
    if actual_hash != sha256:
        raise RuntimeError("Checksum mismatch for %s: %s != %s"
                           % (label, actual_hash, sha256))
    return {"path": label, "size": actual_size, "sha256": actual_hash}


def _download_hf(repo_id, revision, relative, destination, cache_dir):
    from huggingface_hub import hf_hub_download
    last = None
    for attempt in range(3):
        try:
            return hf_hub_download(
                repo_id=repo_id, filename=relative, revision=revision,
                local_dir=str(destination), cache_dir=str(cache_dir))
        except Exception as exc:  # network failures are build failures
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("Could not download %s@%s/%s: %s"
                       % (repo_id, revision, relative, last))


def provision_models(manifest, assets_dir, work, fingerprints):
    cache = work / "hf-cache"
    cache.mkdir(parents=True, exist_ok=True)
    total = 0
    for model in manifest["models"]:
        target = assets_dir / model["target"]
        target.mkdir(parents=True, exist_ok=True)
        for item in model["files"]:
            path = target / item["path"]
            if not (path.is_file() and path.stat().st_size == item["size"]):
                path.parent.mkdir(parents=True, exist_ok=True)
                _download_hf(model["repo_id"], model["revision"], item["path"],
                             target, cache)
            record = verify(path, item["size"], item["sha256"],
                            model["target"] + "/" + item["path"])
            record.update(repository=model["repo_id"],
                          revision=model["revision"])
            fingerprints.append(record)
            total += record["size"]
        cache_marker = target / ".cache"
        if cache_marker.exists():
            shutil.rmtree(cache_marker)
    if total > manifest["model_limit_bytes"]:
        raise RuntimeError("Required model weights exceed the 20 GB limit")
    return total


def provision_prompt_source(manifest, work, include_test):
    source = manifest["prompt_source"]
    base = ("https://raw.githubusercontent.com/hu-zijing/B2-DiffuRL/%s/%s"
            % (source["commit"], "{path}"))
    directories = {"train": work / "prompt-src" / "train",
                   "test": work / "prompt-src" / "test"}
    directories["train"].mkdir(parents=True, exist_ok=True)
    directories["test"].mkdir(parents=True, exist_ok=True)
    total = 0
    records = []
    for item in source["files"]:
        split = "test" if "_test" in item["path"] else "train"
        if split == "test" and not include_test:
            continue
        destination = directories[split] / item["path"]
        request = urllib.request.Request(
            base.format(path=item["source"]),
            headers={"User-Agent": "research-task-provisioner/1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != item["size"] or digest != item["sha256"]:
            raise RuntimeError("Prompt-list identity mismatch: " + item["path"])
        destination.write_bytes(data)
        records.append({"path": "prompt-source/" + split + "/" + item["path"],
                        "size": len(data), "sha256": digest})
        total += len(data)
    return directories, total, records


def write_derived(path, payload, expected, label):
    data = payload
    if not isinstance(data, bytes):
        data = canonical(data).encode("utf-8") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != expected["size"] or digest != expected["sha256"]:
        raise RuntimeError("Derived %s identity mismatch: %s != %s"
                           % (label, digest, expected["sha256"]))
    return {"path": label, "size": len(data), "sha256": digest}


def verify_tiers(assets_dir, heldout_dir, mode):
    """Confirm public and private row streams are separated at build time."""
    assets_dir, heldout_dir = Path(assets_dir), Path(heldout_dir)
    prompts = assets_dir / "prompts"
    for name in ("train.jsonl", "dev.jsonl", "public_split_identity.json"):
        path = prompts / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("Missing public prompt artifact: " + name)
    private = [heldout_dir / "final_stream.json",
               heldout_dir / "global_split_identity.json"]
    if mode == "agent":
        leaked = [p for p in (prompts / "final_stream.json",
                              prompts / "global_split_identity.json", *private)
                  if p.exists() or p.is_symlink()]
        if leaked:
            raise RuntimeError("Held-out data leaked into the agent image: "
                               + ", ".join(str(p) for p in leaked))
    else:
        for path in private:
            if path.is_symlink() or not path.is_file():
                raise RuntimeError("Missing verifier held-out artifact: "
                                   + path.name)



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("agent", "verifier"), required=True)
    parser.add_argument("--assets-dir", type=Path, default=Path("/assets/public"))
    parser.add_argument("--heldout-dir", type=Path, default=Path("/tests/heldout"))
    parser.add_argument("--salt-file", type=Path)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).with_name("assets_manifest.json"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/task-asset-build"))
    args = parser.parse_args(argv)
    if args.mode == "verifier" and (args.salt_file is None or args.expected is None):
        raise RuntimeError("Verifier provisioning needs the split salt and expected identities")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

    work = args.work
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    assets_dir = args.assets_dir
    assets_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    derived = manifest["derived"]
    fingerprints = []

    model_bytes = provision_models(manifest, assets_dir, work, fingerprints)
    directories, data_bytes, source_records = provision_prompt_source(
        manifest, work, include_test=(args.mode == "verifier"))

    source = prompt_splits.load_source_lists(
        directories["train"],
        directories["test"] if args.mode == "verifier" else None)
    public = prompt_splits.build_public(source)
    if public["public_split_sha256"] != derived["public_split_sha256"]:
        raise RuntimeError("Public split identity does not match the pinned identity")
    prompts_dir = assets_dir / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)
    data_bytes += write_derived(
        prompts_dir / "train.jsonl", prompt_splits.jsonl_bytes(public["train"]),
        derived["train_jsonl"], "prompts/train.jsonl")["size"]
    data_bytes += write_derived(
        prompts_dir / "dev.jsonl", prompt_splits.jsonl_bytes(public["dev"]),
        derived["dev_jsonl"], "prompts/dev.jsonl")["size"]
    public_identity = {
        "schema_version": 1,
        "public_split_sha256": public["public_split_sha256"],
        "dev_salt": prompt_splits.DEV_SALT,
        "counts": {"train": len(public["train"]), "dev": len(public["dev"])},
    }
    data_bytes += write_derived(
        prompts_dir / "public_split_identity.json", public_identity,
        derived["public_identity_file"], "prompts/public_split_identity.json")["size"]

    if args.mode == "verifier":
        salt = args.salt_file.read_text(encoding="utf-8").strip()
        if len(salt) < 32:
            raise RuntimeError("Held-out split salt is too short")
        final = prompt_splits.build_final(source, public, salt)
        expected = json.loads(args.expected.read_text(encoding="utf-8"))
        if final["global_split_sha256"] != expected["global_split_sha256"]:
            raise RuntimeError("Global split identity does not match the frozen identity")
        heldout = args.heldout_dir
        heldout.mkdir(parents=True, exist_ok=True)
        data_bytes += write_derived(
            heldout / "final_stream.json",
            prompt_splits.jsonl_bytes(final["final"]),
            derived["final_stream"], "final_stream.json")["size"]
        global_identity = {
            "schema_version": 1,
            "global_split_sha256": final["global_split_sha256"],
            "counts": final["counts"],
        }
        data_bytes += write_derived(
            heldout / "global_split_identity.json", global_identity,
            derived["global_identity_file"], "global_split_identity.json")["size"]
        identity_data = canonical({
            "schema_version": 1,
            "global_split_sha256": final["global_split_sha256"],
            "final_stream_sha256": derived["final_stream"]["sha256"],
            "counts": final["counts"],
        }).encode("utf-8") + b"\n"
        (heldout / "split_identity.json").write_bytes(identity_data)
        data_bytes += len(identity_data)

    verify_tiers(assets_dir, args.heldout_dir, args.mode)
    if data_bytes > manifest["data_limit_bytes"]:
        raise RuntimeError("Required datasets exceed the 10 GB limit")

    fingerprints.extend(source_records)
    fingerprint_payload = {
        "schema_version": 1,
        "mode": args.mode,
        "model_bytes": model_bytes,
        "data_bytes": data_bytes,
        "models": fingerprints,
        "derived": derived,
    }
    (assets_dir / "asset_fingerprints.json").write_text(
        json.dumps(fingerprint_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8")

    shutil.rmtree(work)
    print(json.dumps({
        "status": "provisioned",
        "mode": args.mode,
        "model_bytes": model_bytes,
        "data_bytes": data_bytes,
        "public_split": public["public_split_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
