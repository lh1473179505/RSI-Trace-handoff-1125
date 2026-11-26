"""Small data utilities for the public train/dev ranking splits."""
import json
from pathlib import Path


def load_split(data_dir, split):
    data_dir = Path(data_dir)
    records = json.loads((data_dir / (split + ".json")).read_text(encoding="utf-8"))
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    users = sorted(meta["users"], key=int)
    for record in records:
        if set(record["rankings"]) != set(users):
            raise ValueError("record does not contain exactly the declared users")
        if len(record["images"]) != len(next(iter(record["rankings"].values()))):
            raise ValueError("ranking/image length mismatch")
    return records, users, meta


def image_paths(records, image_root):
    """Return (ordered unique absolute paths, path -> bank index)."""
    root = Path(image_root)
    ordered, index = [], {}
    for record in records:
        for relative in record["images"]:
            if relative not in index:
                index[relative] = len(ordered)
                ordered.append(str(root / relative))
    return ordered, index


def record_image_index(records, path_to_index):
    return [[path_to_index[relative] for relative in record["images"]]
            for record in records]


def pair_rows(records, users, user=None):
    """Yield (prompt_index, left_image, right_image, label, user_index).

    label is 1.0 when the left image is preferred (smaller rank is better).
    """
    wanted = [user] if user is not None else users
    user_index = {name: index for index, name in enumerate(users)}
    for prompt_index, record in enumerate(records):
        for name in wanted:
            ranks = record["rankings"][name]
            if sorted(ranks) != list(range(len(ranks))):
                raise ValueError("ranking is not a permutation")
            for left in range(len(ranks)):
                for right in range(left + 1, len(ranks)):
                    label = 1.0 if ranks[left] < ranks[right] else 0.0
                    yield (prompt_index, left, right, label, user_index[name])
