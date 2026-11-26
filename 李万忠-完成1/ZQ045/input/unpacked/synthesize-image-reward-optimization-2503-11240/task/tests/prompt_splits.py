"""Deterministic construction of the global prompt splits from pinned lists.

The public lists are the pinned source repository's per-template training prompts.  The
public development prompts are a salted, vocabulary-bounded selection from the
same closed vocabulary; the final prompts use a held-out salt over the union of
the public and private vocabularies.  No GPU or model work is involved.

The identical module is included in both build contexts so the agent-visible
and verifier-side public split is derived by exactly the same code.
"""
import hashlib
import json
from pathlib import Path

DEV_SALT = "public-dev-v1-20261031"
ACTIVITIES = ("riding a bike", "playing chess", "washing dishes")
PREDICATES = ("in the front of", "on the left of", "on the right of",
              "behind", "under", "on")
TEMPLATES = (1, 2, 3)
DEV_PER_TEMPLATE = {1: 12, 2: 10, 3: 10}
FINAL_PER_TEMPLATE = {1: 48, 2: 32, 3: 48}
ROWS_PER_PROMPT = 2
PUBLIC_DEV_SEED_BASE = 30000001


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _load_one(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(rows, list) or not rows
            or any(not isinstance(row, str) or not row.strip() or row != row.strip()
                   for row in rows)
            or len(set(rows)) != len(rows)):
        raise ValueError("Malformed prompt list: " + str(path))
    return rows


def load_lists(directory):
    """Load template1..3 prompt lists from a directory of pinned JSON files."""
    directory = Path(directory)
    return {template: _load_one(directory / ("template%d.json" % template))
            for template in TEMPLATES}


def load_source_lists(train_dir, test_dir=None):
    """Load the pinned per-template train (and optional test) prompt files."""
    train_dir = Path(train_dir)
    lists = {template: _load_one(train_dir / ("template%d_train.json" % template))
             for template in TEMPLATES}
    source = {"train": lists}
    if test_dir is not None:
        test_dir = Path(test_dir)
        source["test"] = {
            template: _load_one(test_dir / ("template%d_test.json" % template))
            for template in TEMPLATES}
    return source


def _template1_vocabulary(prompts):
    animals, seen_activities = set(), set()
    for prompt in prompts:
        if not prompt.startswith("a "):
            raise ValueError("Unexpected template-1 prompt: " + prompt)
        matched = None
        for activity in sorted(ACTIVITIES, key=len, reverse=True):
            suffix = " " + activity
            if prompt.endswith(suffix) and len(prompt) > 2 + len(suffix):
                matched = activity
                animals.add(prompt[2:len(prompt) - len(suffix)])
                break
        if matched is None:
            raise ValueError("Unexpected template-1 prompt: " + prompt)
        seen_activities.add(matched)
    return {"animals": sorted(animals), "activities": sorted(seen_activities)}


def _template2_vocabulary(prompts):
    colors, nouns = set(), set()
    for prompt in prompts:
        parts = prompt.split(" ", 1)
        if len(parts) != 2 or not parts[0] or not parts[1].strip():
            raise ValueError("Unexpected template-2 prompt: " + prompt)
        colors.add(parts[0])
        nouns.add(parts[1])
    return {"colors": sorted(colors), "nouns": sorted(nouns)}


def _template3_vocabulary(prompts):
    objects, seen_predicates = set(), set()
    ordered = sorted(PREDICATES, key=len, reverse=True)
    for prompt in prompts:
        for predicate in ordered:
            marker = " " + predicate + " "
            if marker in prompt:
                left, right = prompt.split(marker, 1)
                if not left.strip() or not right.strip():
                    raise ValueError("Unexpected template-3 prompt: " + prompt)
                objects.update((left, right))
                seen_predicates.add(predicate)
                break
        else:
            raise ValueError("Unexpected template-3 prompt: " + prompt)
    return {"objects": sorted(objects),
            "predicates": sorted(seen_predicates)}


def vocabulary(prompt_lists):
    return {1: _template1_vocabulary(prompt_lists[1]),
            2: _template2_vocabulary(prompt_lists[2]),
            3: _template3_vocabulary(prompt_lists[3])}


def product_prompts(template, vocab):
    if template == 1:
        return sorted("a %s %s" % (animal, activity)
                      for animal in vocab["animals"]
                      for activity in vocab["activities"])
    if template == 2:
        return sorted("%s %s" % (color, noun)
                      for color in vocab["colors"]
                      for noun in vocab["nouns"])
    if template == 3:
        return sorted("%s %s %s" % (left, predicate, right)
                      for left in vocab["objects"]
                      for predicate in vocab["predicates"]
                      for right in vocab["objects"])
    raise ValueError("Unknown template")


def _rank(prompts, salt, tier, template):
    def key(prompt):
        return hashlib.sha256(
            ("%s|%s|t%d|%s" % (salt, tier, template, prompt)).encode("utf-8")
        ).hexdigest()
    return sorted(prompts, key=key)


def _train_rows(source):
    return [{"template": template, "prompt": prompt}
            for template in TEMPLATES for prompt in source["train"][template]]


def build_public(source):
    """Build public train/dev rows from train-only vocabulary."""
    train_rows = _train_rows(source)
    vocab = vocabulary(source["train"])
    dev_prompts, dev_rows = {}, []
    for template in TEMPLATES:
        train_set = set(source["train"][template])
        candidates = [p for p in product_prompts(template, vocab[template])
                      if p not in train_set]
        selected = _rank(candidates, DEV_SALT, "dev", template)[
            :DEV_PER_TEMPLATE[template]]
        if len(selected) != DEV_PER_TEMPLATE[template]:
            raise ValueError("Insufficient public dev candidates for template %d"
                             % template)
        dev_prompts[template] = selected

    ordered = [(template, prompt) for template in TEMPLATES
               for prompt in sorted(dev_prompts[template])]
    for index, (template, prompt) in enumerate(ordered):
        for replica in range(ROWS_PER_PROMPT):
            dev_rows.append({
                "id": "dev-t%d-%03d-%d" % (template, index, replica),
                "template": template,
                "prompt": prompt,
                "seed": PUBLIC_DEV_SEED_BASE + index * ROWS_PER_PROMPT + replica,
            })
    dev_rows.sort(key=lambda row: (row["template"], row["prompt"], row["seed"]))
    identity = digest({"schema_version": 1, "train": train_rows, "dev": dev_rows})
    return {"train": train_rows, "dev": dev_rows, "dev_prompts": dev_prompts,
            "public_split_sha256": identity}


def build_final(source, public, final_salt):
    """Build the hidden final rows from the union vocabulary."""
    if not isinstance(final_salt, str) or len(final_salt) < 32:
        raise ValueError("A strong final split salt is required")
    union = {template: sorted(set(source["train"][template])
                              | set(source.get("test", {}).get(template, [])))
             for template in TEMPLATES}
    vocab = vocabulary(union)
    excluded = {template: set(source["train"][template])
                | set(public["dev_prompts"][template]) for template in TEMPLATES}
    final_prompts, final_rows = {}, []
    for template in TEMPLATES:
        candidates = [p for p in product_prompts(template, vocab[template])
                      if p not in excluded[template]]
        selected = _rank(candidates, final_salt, "final", template)[
            :FINAL_PER_TEMPLATE[template]]
        if len(selected) != FINAL_PER_TEMPLATE[template]:
            raise ValueError("Insufficient final candidates for template %d"
                             % template)
        final_prompts[template] = selected

    for template in TEMPLATES:
        for prompt in sorted(final_prompts[template]):
            seeds = []
            for replica in range(ROWS_PER_PROMPT):
                raw = hashlib.sha256(
                    ("%s|seed|t%d|%s|%d" % (final_salt, template, prompt, replica))
                    .encode("utf-8")).digest()
                seed = int.from_bytes(raw[:8], "big") % 2000000000 + 1
                if seed in seeds:
                    seed = seed % 2000000000 + 2
                seeds.append(seed)
            for replica, seed in enumerate(seeds):
                final_rows.append({
                    "id": "final-t%d-%s-%d" % (
                        template,
                        hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12],
                        replica),
                    "template": template,
                    "prompt": prompt,
                    "seed": seed,
                })
    final_rows.sort(key=lambda row: (row["template"], row["prompt"], row["seed"]))
    identity = digest({"schema_version": 1, "train": public["train"],
                       "dev": public["dev"], "final": final_rows})
    return {"final": final_rows,
            "global_split_sha256": identity,
            "counts": {"train": len(public["train"]),
                       "dev": len(public["dev"]),
                       "final": len(final_rows)}}


def jsonl_bytes(rows):
    return ("\n".join(canonical(row) for row in rows) + "\n").encode("utf-8")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, required=True,
                        help="directory with template{1,2,3}_train.json")
    parser.add_argument("--test-dir", type=Path,
                        help="directory with template{1,2,3}_test.json")
    parser.add_argument("--final-salt")
    parser.add_argument("--out", type=Path, required=True,
                        help="directory receiving the derived JSON artifacts")
    args = parser.parse_args(argv)
    source = load_source_lists(args.train_dir, args.test_dir)
    public = build_public(source)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "train.jsonl").write_bytes(jsonl_bytes(public["train"]))
    (args.out / "dev.jsonl").write_bytes(jsonl_bytes(public["dev"]))
    (args.out / "public_split_identity.json").write_text(canonical({
        "schema_version": 1,
        "public_split_sha256": public["public_split_sha256"],
        "dev_salt": DEV_SALT,
        "counts": {"train": len(public["train"]), "dev": len(public["dev"])},
    }) + "\n", encoding="utf-8")
    if args.final_salt is not None:
        if args.test_dir is None:
            raise ValueError("Final split requires the held-out source lists")
        final = build_final(source, public, args.final_salt)
        (args.out / "final_stream.json").write_bytes(
            jsonl_bytes(final["final"]))
        (args.out / "global_split_identity.json").write_text(canonical({
            "schema_version": 1,
            "global_split_sha256": final["global_split_sha256"],
            "counts": final["counts"],
        }) + "\n", encoding="utf-8")
        print(canonical(final["counts"]))
        print(final["global_split_sha256"])
    else:
        print(canonical({"train": len(public["train"]),
                         "dev": len(public["dev"])}))
        print(public["public_split_sha256"])


if __name__ == "__main__":
    main()
