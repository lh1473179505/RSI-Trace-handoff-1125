"""Materialize the identity-linked image-ranking dataset from pinned bytes.

This script is CPU-only. It extracts the pinned archive, validates every
annotation, computes one global prompt split, and writes either the public
train/dev view (agent image) or the public view plus the hidden final view
(verifier image). No GPU code and no network access are used here.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path, PurePosixPath
import tarfile

from PIL import Image

SEED = b"preference-panel-v1"
SPLIT_NAMES = ("train", "dev", "final")
SPLIT_COUNTS = {"train": 240, "dev": 80, "final": 80}
EXPECTED_PROMPTS = 400
EXPECTED_USERS = 10
DATASET_LIMIT_BYTES = 10_000_000_000


def sha256_file(path, chunk=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def split_key(prompt):
    return hashlib.sha256(SEED + b"\n" + prompt.encode("utf-8")).hexdigest()


def prompt_id(prompt):
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def safe_extract(archive, destination):
    members = archive.getmembers()
    for member in members:
        name = PurePosixPath(member.name)
        if (member.issym() or member.islnk() or name.is_absolute()
                or ".." in name.parts or not (member.isfile() or member.isdir())):
            raise ValueError("unsafe tar member: " + member.name)
    archive.extractall(destination, members=members)


def index_images(root):
    found = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if path.name in found:
            raise ValueError("duplicate image basename in archive: " + path.name)
        found[path.name] = path
    if not found:
        raise ValueError("archive contains no images")
    return found


def load_and_validate(annotation_path):
    records = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != EXPECTED_PROMPTS:
        raise ValueError("expected %d source prompts" % EXPECTED_PROMPTS)
    users = None
    seen_prompts = set()
    for record in records:
        if set(record) != {"prompt", "rank", "image_path", "raw_annotations"}:
            raise ValueError("unexpected source record keys")
        prompt = record["prompt"]
        images = record["image_path"]
        annotations = record["raw_annotations"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("empty prompt")
        if prompt in seen_prompts:
            raise ValueError("duplicate prompt text")
        seen_prompts.add(prompt)
        if not isinstance(images, list) or not 9 <= len(images) <= 10:
            raise ValueError("unexpected image count")
        if len(set(images)) != len(images) or any("/" in x for x in images):
            raise ValueError("image paths must be unique basenames")
        if not isinstance(annotations, list) or len(annotations) != EXPECTED_USERS:
            raise ValueError("expected %d annotations per prompt" % EXPECTED_USERS)
        prompt_users = []
        for entry in annotations:
            if set(entry) != {"annotation", "user_hash"}:
                raise ValueError("unexpected annotation keys")
            user = entry["user_hash"]
            ranks = entry["annotation"]
            if type(user) is not int:
                raise ValueError("user_hash must be an integer")
            if (not isinstance(ranks, list) or sorted(ranks) != list(range(len(images)))
                    or any(type(x) is not int for x in ranks)):
                raise ValueError("rank vector is not a permutation")
            prompt_users.append(user)
        if len(set(prompt_users)) != EXPECTED_USERS:
            raise ValueError("users are not unique within a prompt")
        if users is None:
            users = set(prompt_users)
        elif set(prompt_users) != users:
            raise ValueError("user panel differs across prompts")
    if len(users) != EXPECTED_USERS:
        raise ValueError("unexpected user panel size")
    return records, sorted(users)


def assign_splits(records):
    ordered = sorted(records, key=lambda row: split_key(row["prompt"]))
    assignment = {}
    for index, record in enumerate(ordered):
        if index < SPLIT_COUNTS["train"]:
            name = "train"
        elif index < SPLIT_COUNTS["train"] + SPLIT_COUNTS["dev"]:
            name = "dev"
        else:
            name = "final"
        assignment[prompt_id(record["prompt"])] = name
    if {name: list(assignment.values()).count(name) for name in SPLIT_NAMES} != SPLIT_COUNTS:
        raise ValueError("split counts differ from the frozen policy")
    identity = [{"prompt_sha256": key, "split": assignment[key]}
                for key in sorted(assignment)]
    digest = hashlib.sha256(canonical(identity)).hexdigest()
    return assignment, identity, digest


def materialize_record(record, source_images, destination_images, taken_ids):
    prompt = record["prompt"]
    digest = prompt_id(prompt)
    images = []
    for basename in record["image_path"]:
        if basename not in source_images:
            raise ValueError("missing image in archive: " + basename)
        image_key = hashlib.sha256(
            ("image\x00" + digest + "\x00" + basename).encode("utf-8")).hexdigest()[:24]
        relative = "images/" + image_key + ".jpg"
        if relative in taken_ids:
            raise ValueError("image id collision")
        taken_ids.add(relative)
        target = destination_images / (image_key + ".jpg")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_images[basename], target)
        try:
            with Image.open(target) as check:
                check.verify()
        except Exception as exc:
            raise ValueError("invalid image bytes: " + basename) from exc
        images.append(relative)
    rankings = {str(entry["user_hash"]): list(entry["annotation"])
                for entry in record["raw_annotations"]}
    return {"prompt_id": digest, "prompt": prompt, "images": images,
            "rankings": rankings}


def count_record_stats(records):
    """Counts are identical whether read from materialized rows or annotations."""
    images = sum(len(record["image_path"]) for record in records)
    pairs = sum(len(record["image_path"]) * (len(record["image_path"]) - 1) // 2
                for record in records)
    return {"prompts": len(records), "images": images, "pairs_per_user": pairs}


def prepare(annotation_path, extracted_root, public_root, heldout_root=None, mode="agent"):
    if mode not in {"agent", "verifier"}:
        raise ValueError("unsupported preparation mode")
    if mode == "agent" and heldout_root is not None:
        raise ValueError("agent image must not receive a heldout destination")
    if mode == "verifier" and heldout_root is None:
        raise ValueError("verifier image requires a heldout destination")

    records, users = load_and_validate(annotation_path)
    assignment, identity, split_digest = assign_splits(records)
    source_images = index_images(extracted_root)
    required = {name for record in records for name in record["image_path"]}
    missing = sorted(required - set(source_images))
    if missing:
        raise ValueError("archive is missing annotated images: %s" % missing[:5])
    if heldout_root is not None and Path(heldout_root).resolve().is_relative_to(Path(public_root).resolve()):
        raise ValueError("heldout root must not be inside the public root")

    public_root = Path(public_root)
    (public_root / "images").mkdir(parents=True, exist_ok=True)
    (public_root / "data").mkdir(parents=True, exist_ok=True)
    if heldout_root is not None:
        heldout_root = Path(heldout_root)
        (heldout_root / "images").mkdir(parents=True, exist_ok=True)

    taken, buckets = set(), {name: [] for name in SPLIT_NAMES}
    for record in records:
        name = assignment[prompt_id(record["prompt"])]
        if name == "final" and heldout_root is None:
            # The agent image must never read or copy hidden-final assets. Skip
            # materialization entirely; the final counts below still come from
            # the pinned annotation so public meta.json matches the verifier.
            continue
        destination_images = (heldout_root if name == "final" else public_root) / "images"
        buckets[name].append(materialize_record(
            record, source_images, destination_images, taken))

    for name in ("train", "dev"):
        (public_root / "data" / (name + ".json")).write_text(
            json.dumps(buckets[name], sort_keys=True, indent=1) + "\n", encoding="utf-8")

    public_prompt_ids = {record["prompt_id"] for name in ("train", "dev")
                         for record in buckets[name]}
    final_prompt_ids = {prompt_id(record["prompt"]) for record in records
                        if assignment[prompt_id(record["prompt"])] == "final"}
    if public_prompt_ids & final_prompt_ids:
        raise ValueError("public/heldout prompt overlap")
    if (public_root / "data" / "final.json").exists():
        raise ValueError("hidden final split must not be written under the public root")

    stats = {name: count_record_stats(
        [record for record in records if assignment[prompt_id(record["prompt"])] == name])
        for name in SPLIT_NAMES}
    meta = {
        "annotation_sha256": sha256_file(annotation_path),
        "dataset": "HPDv2 test split",
        "heldout_available_here": mode == "verifier",
        "metric_pair_rule": "rank 0 is best; for an unordered image pair (i,j), i is preferred iff rank[i] < rank[j]",
        "public_splits": ["train", "dev"],
        "seed": SEED.decode("ascii"),
        "source_prompts": EXPECTED_PROMPTS,
        "source_revision": "bb0f2563e451e11c3f376b2ba93615db00e042e1",
        "split_algorithm": "ascending sha256(seed + newline + prompt); first 240 train, next 80 dev, last 80 final",
        "split_sha256": split_digest,
        "splits": stats,
        "users": [str(user) for user in users],
    }
    (public_root / "data" / "meta.json").write_text(
        json.dumps(meta, sort_keys=True, indent=1) + "\n", encoding="utf-8")

    if heldout_root is not None:
        (heldout_root / "final.json").write_text(
            json.dumps(buckets["final"], sort_keys=True, indent=1) + "\n", encoding="utf-8")
        private_meta = dict(meta, heldout_prompt_sha256=[row["prompt_id"] for row in buckets["final"]],
                            split_identity=identity)
        (heldout_root / "meta.json").write_text(
            json.dumps(private_meta, sort_keys=True, indent=1) + "\n", encoding="utf-8")

    public_ids = {path.name for path in (public_root / "images").rglob("*") if path.is_file()}
    if heldout_root is not None:
        heldout_ids = {path.name for path in (heldout_root / "images").rglob("*") if path.is_file()}
        if public_ids & heldout_ids:
            raise ValueError("public/heldout image overlap")
        heldout_meta = json.loads((heldout_root / "meta.json").read_text(encoding="utf-8"))
        if set(heldout_meta["heldout_prompt_sha256"]) & {
                row["prompt_id"] for name in ("train", "dev") for row in buckets[name]}:
            raise ValueError("public/heldout prompt overlap")
    if any(path.is_symlink() for root in (public_root, heldout_root or public_root)
           for path in Path(root).rglob("*")):
        raise ValueError("prepared data must not contain symlinks")

    dataset_bytes = sum(path.stat().st_size for path in source_images.values())
    dataset_bytes += Path(annotation_path).stat().st_size
    prepared_bytes = sum(path.stat().st_size for root in (public_root, heldout_root)
                         if root is not None for path in Path(root).rglob("*") if path.is_file())
    if dataset_bytes > DATASET_LIMIT_BYTES:
        raise ValueError("prepared dataset exceeds the 10 decimal GB limit")
    return {"mode": mode, "split_sha256": split_digest, "splits": stats,
            "users": [str(user) for user in users], "source_dataset_bytes": dataset_bytes,
            "prepared_bytes": prepared_bytes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--extracted", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--mode", choices=("agent", "verifier"), required=True)
    args = parser.parse_args(argv)
    result = prepare(args.annotations, args.extracted, args.public, args.heldout, args.mode)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
