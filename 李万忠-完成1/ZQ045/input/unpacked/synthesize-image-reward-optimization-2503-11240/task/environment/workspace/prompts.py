"""Prompt-split loading and deterministic training-prompt sampling."""
import json
import random
from pathlib import Path

TEMPLATES = (1, 2, 3)


def load_jsonl(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        raise ValueError("Empty prompt split: " + str(path))
    return rows


def load_train(prompts_dir):
    rows = load_jsonl(Path(prompts_dir) / "train.jsonl")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or row.get("template") not in TEMPLATES
                or not isinstance(row.get("prompt"), str) or not row["prompt"]):
            raise ValueError("Malformed training prompt row")
        key = (row["template"], row["prompt"])
        if key in seen:
            raise ValueError("Duplicate training prompt")
        seen.add(key)
    return rows


def load_dev(prompts_dir, limit=None):
    rows = load_jsonl(Path(prompts_dir) / "dev.jsonl")
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or row.get("template") not in TEMPLATES
                or not isinstance(row.get("prompt"), str)
                or type(row.get("seed")) is not int):
            raise ValueError("Malformed development prompt row")
        if row.get("id") in seen:
            raise ValueError("Duplicate development row id")
        seen.add(row.get("id"))
    if limit:
        rows = rows[:limit]
    return rows


def sample_training_batch(train_rows, prompt_batch, images_per_prompt, rng):
    """Sample prompts with replacement and repeat each for several rollouts.

    Returns (prompts, group_ids, source_rows) where group_ids[i] is the sampled
    prompt index for sample i and source_rows[i] is the original split row.
    """
    chosen = [rng.choice(train_rows) for _ in range(prompt_batch)]
    prompts, groups, source = [], [], []
    for group, row in enumerate(chosen):
        for _ in range(images_per_prompt):
            prompts.append(row["prompt"])
            groups.append(group)
            source.append(row)
    return prompts, groups, source
