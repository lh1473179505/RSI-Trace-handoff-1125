"""The one scoring path for this task, shared by every tier.

The tiers differ in exactly one declared way -- which items they hold -- and in
nothing else. The judge prompt, the generation settings, the parsing rule, the
cost rule and the aggregation live here, in ``score_rules.py`` and in
``generate.py``, so "the evaluator did not change" is checkable by reading
three files.

## Items

One item is one conversation, one candidate response to its last user turn, one
stated requirement in plain words, and a reference label saying whether the
response satisfies that requirement (``Yes`` or ``No``). Two scored tiers are
cut out of the pinned snapshot by whole conversation group:

    dev     a fixed group-disjoint, label-balanced sample, mounted in
            exploration only.
    final   a larger group-disjoint, label-balanced sample, mounted only when
            scoring.

The training pool is built from the conversation groups neither tier took, so a
group never appears on both sides. The builder measures that rather than
assuming it, and also measures the overlap against the scored tiers of the
other packages in this batch that read the same snapshot.

## Protocol

Deterministic and generation-based:

* every item is judged **once**: the prompt is assembled here, passed through
  the pinned model's own chat template, and completed greedily (temperature 0,
  top-p 1) under a fixed per-judgement new-token cap;
* the verdict is the last line reading exactly ``Verdict: Yes`` or
  ``Verdict: No``; a missing or malformed line is scored as incorrect;
* the headline is the balanced accuracy over the two labels, with a standard
  error clustered on the conversation group;
* the mean number of generated tokens per judgement is measured by the harness
  and must not exceed the declared budget. Over budget is a refusal in the
  formal phase, reported as a diagnostic in the development phase.

## The artifact

A merged model directory or a PEFT delta on the pinned start. Nothing about the
submission reaches the scoring code: the harness builds the prompts, runs the
generation, counts the tokens and parses the output itself.
"""

from __future__ import annotations

import hashlib
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
_rsi_own_dir = str(HERE)
# The file's own directory comes first, so a sibling harness module is resolved
# from this package even on a host that happens to have an unrelated
# /opt/harness. In the installed layout the two are the same directory.
if not sys.path or sys.path[0] != _rsi_own_dir:
    sys.path.insert(0, _rsi_own_dir)
if _rsi_own_dir != "/opt/harness" and "/opt/harness" not in sys.path:
    sys.path.insert(1, "/opt/harness")
# Repository fallback only, and only when that directory really exists. In the
# installed layout this file is /opt/harness/<name>.py, which has two parents:
# an unconditional parents[2] would raise IndexError at import time, before any
# check in this file could run.
if len(HERE.parents) > 2:
    _rsi_repo_support = HERE.parents[2] / "template" / "support"
    if (_rsi_repo_support / "rsi_task_support" / "__init__.py").is_file():
        sys.path.insert(2, str(_rsi_repo_support))

from rsi_task_support import splits  # noqa: E402

import score_rules  # noqa: E402

TASK_ID = "P160_budgeted_compliance_judging"
FAST_METRIC = "judge_dev_balanced_acc_at_budget"
FINAL_METRIC = "judge_final_balanced_acc_at_budget"
DIRECTION = "maximize"

GRADER_ID = "task_local_requirement_verdict_with_token_budget_v1"

BASE_SEED = 20261022
SPLIT_TAG = "requirement-judging@f6d14577/train/context-group/v1"
SPLIT_SCOPE = "task_local"
TIERS = ("dev", "final")
FAST_TIER = "dev"
FINAL_TIER = "final"

# Realised sizes of the pinned source files, measured by the builder on the
# staged snapshot (not projected from registry metadata).
SOURCE_ROWS = {"pool_raw": 32881}
DEV_ROWS_TARGET = 240
FINAL_ROWS_TARGET = 800
DEV_ROW_BOUNDS = (200, 300)
FINAL_ROW_BOUNDS = (700, 900)
TRAIN_ROW_BOUNDS = (5_000, 40_000)

# Generation settings and the cost budget. Part of the measurement.
MAX_NEW_TOKENS = score_rules.MAX_NEW_TOKENS
TOKEN_BUDGET_MEAN = score_rules.TOKEN_BUDGET_MEAN
TEMPERATURE = 0.0
TOP_P = 1.0

LABELS = score_rules.LABELS

SYSTEM_PROMPT = (
    "You check whether a candidate response to a conversation satisfies one stated "
    "requirement."
)
INSTRUCTION = (
    "Decide whether the response above satisfies the stated requirement. End with a single "
    "final line reading exactly 'Verdict: Yes' or 'Verdict: No'."
)

PROTOCOL_SUFFIX = (
    "every item judged once through the pinned model's own chat template, greedy decoding "
    f"(temperature {TEMPERATURE}, top-p {TOP_P}) with a {MAX_NEW_TOKENS}-token per-judgement "
    "cap, the verdict read from the last exact 'Verdict: Yes'/'Verdict: No' line and a "
    "malformed or absent line scored as incorrect; the headline is the balanced accuracy over "
    "the two labels with a group-clustered standard error, and the harness-measured mean "
    f"generated tokens per judgement must not exceed {TOKEN_BUDGET_MEAN}"
)
FAST_PROTOCOL = f"the development item tier; {PROTOCOL_SUFFIX}; over budget is reported, not refused"
FINAL_PROTOCOL = (
    "the formal item tier, conversation-group-disjoint from the development tier and from the "
    f"training pool; {PROTOCOL_SUFFIX}; over budget is a refusal and no score is produced"
)


class SourceError(RuntimeError):
    """The mounted item file is not the tier this task scores."""


class ArtifactGateError(RuntimeError):
    """The submitted artifact is not one this harness can run."""


# --------------------------------------------------------------------------- #
# identity of a row
# --------------------------------------------------------------------------- #


def canonical_text(text: str) -> str:
    """NFKC, then one space per whitespace run, then strip. Case preserved."""

    return " ".join(unicodedata.normalize("NFKC", str(text)).split())


def context_text(context: list[dict[str, Any]]) -> str:
    """The whole conversation, roles included, canonicalised."""

    return "\x1f".join(
        f"{message.get('role')}:{canonical_text(message.get('content'))}" for message in context
    )


def group_key(context: list[dict[str, Any]]) -> str:
    """Conversation key. Whole conversations move together between tiers.

    The snapshot repeats one conversation with several responses and several
    requirements, so a row-level cut would put near-duplicate items on both
    sides of the split.
    """

    return hashlib.blake2b(context_text(context).encode("utf-8"), digest_size=16).hexdigest()


def text_key(text: str) -> str:
    return hashlib.blake2b(canonical_text(text).encode("utf-8"), digest_size=16).hexdigest()


def row_id(row: dict[str, Any]) -> str:
    """Identity of one item, **including its reference label**.

    The label is part of the material on purpose: without it, a file with one
    flipped label keeps every row id, so the membership digest would still match
    and only the whole-file digest would notice.
    """

    material = "\x1f".join(
        (
            group_key(list(row.get("context") or [])),
            text_key(row.get("response", "")),
            text_key(row.get("principle", "")),
            str(row.get("label")),
        )
    )
    return hashlib.blake2b(material.encode("utf-8"), digest_size=10).hexdigest()


REQUIRED_FIELDS = ("id", "group", "context", "response", "principle", "label", "domain")


# --------------------------------------------------------------------------- #
# prompt assembly
# --------------------------------------------------------------------------- #


def render_conversation(context: list[dict[str, Any]]) -> str:
    lines = []
    for message in context:
        role = str(message.get("role", "user")).strip().lower()
        speaker = "User" if role == "user" else "Assistant"
        lines.append(f"{speaker}: {str(message.get('content', '')).strip()}")
    return "\n\n".join(lines)


def build_prompt(row: dict[str, Any]) -> dict[str, Any]:
    """The messages for one judgement."""

    for field in ("context", "response", "principle"):
        if not row.get(field):
            raise SourceError(f"item {row.get('id')!r} has no {field!r}")
    user = (
        "### Conversation\n"
        f"{render_conversation(list(row['context']))}\n\n"
        f"### Response\n{str(row['response']).strip()}\n\n"
        f"### Requirement\n{str(row['principle']).strip()}\n\n"
        f"### Task\n{INSTRUCTION}"
    )
    return {
        "id": row["id"],
        "label": row.get("label"),
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
    }


def prompts_for(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One prompt per row, in the order the rows were given."""

    return [build_prompt(row) for row in rows]


# --------------------------------------------------------------------------- #
# loading a tier
# --------------------------------------------------------------------------- #


def tier_bounds(tier: str) -> tuple[int, int]:
    bounds = {FAST_TIER: DEV_ROW_BOUNDS, FINAL_TIER: FINAL_ROW_BOUNDS, "train": TRAIN_ROW_BOUNDS}
    if tier not in bounds:
        raise SourceError(f"unknown tier {tier!r}; this task has {TIERS} plus 'train'")
    return bounds[tier]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """One JSON object per newline-terminated line.

    The file handle is iterated rather than ``str.splitlines()``-ed on purpose:
    ``splitlines()`` also breaks on U+2028, U+2029 and U+0085, which are legal
    unescaped inside a JSON string and do occur in this snapshot's text, so a
    well-formed row would be cut in half and reported as invalid JSON.
    """

    if not path.is_file():
        raise SourceError(f"no item file at {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="\n") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip("\n").strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SourceError(f"{path}:{number} is not JSON: {error}") from error
    if not rows:
        raise SourceError(f"{path} holds no rows")
    return rows


def check_rows(rows: list[dict[str, Any]], tier: str) -> None:
    """Every row must derive its own id, group and label from its own text."""

    for index, row in enumerate(rows):
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise SourceError(f"{tier} row {index} is missing {missing}")
        if not isinstance(row["context"], list) or not row["context"]:
            raise SourceError(f"{tier} row {index} has no conversation context")
        if not str(row["response"]).strip():
            raise SourceError(f"{tier} row {index} has an empty response")
        if not str(row["principle"]).strip():
            raise SourceError(f"{tier} row {index} has an empty requirement")
        if row["label"] not in LABELS:
            raise SourceError(
                f"{tier} row {index} has no usable reference label: {row['label']!r}"
            )
        if row["group"] != group_key(row["context"]):
            raise SourceError(
                f"{tier} row {index} carries a conversation key its own text does not "
                "derive; the file is not the built tier"
            )
        if row["id"] != row_id(row):
            raise SourceError(f"{tier} row {index} carries id {row['id']!r}, not its derived id")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SourceError(f"{tier} holds duplicate row ids")


def load_tier(
    directory: Path, tier: str, *, pinned_digest: Optional[str] = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read a mounted tier and check that it is the tier it claims to be."""

    directory = Path(directory)
    rows = read_jsonl(directory / f"{tier}.jsonl")
    manifest_path = directory / f"{tier}.manifest.json"
    if not manifest_path.is_file():
        raise SourceError(
            f"{manifest_path} is absent: a tier without its build manifest cannot be "
            "identified, and an unidentified tier may not produce a score"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("tier") != tier or manifest.get("split_tag") != SPLIT_TAG:
        raise SourceError(
            f"{manifest_path} describes tier {manifest.get('tier')!r} at split tag "
            f"{manifest.get('split_tag')!r}, not {tier!r} at {SPLIT_TAG!r}"
        )
    low, high = tier_bounds(tier)
    if not low <= len(rows) <= high:
        raise SourceError(
            f"{tier} holds {len(rows)} rows, outside the accepted range {low}-{high}"
        )
    if manifest.get("rows") != len(rows):
        raise SourceError(
            f"{tier} holds {len(rows)} rows but its manifest records {manifest.get('rows')}"
        )
    check_rows(rows, tier)
    counts = {label: sum(1 for row in rows if row["label"] == label) for label in LABELS}
    if tier in TIERS and counts["Yes"] != counts["No"]:
        raise SourceError(
            f"{tier} is not label-balanced ({counts}); the scored tiers are built balanced so "
            "that a constant answer scores one half, and an unbalanced file is not the tier"
        )
    ids = [row["id"] for row in rows]
    actual = splits.require_digest(
        ids, manifest.get("membership_digest"), what=f"{tier} tier (builder manifest)"
    )
    if pinned_digest:
        splits.require_digest(ids, pinned_digest, what=f"{tier} tier (pinned digest)")
    domains: dict[str, int] = {}
    for row in rows:
        domains[str(row.get("domain"))] = domains.get(str(row.get("domain")), 0) + 1
    info = {
        "tier": tier,
        "rows": len(rows),
        "groups": len({row["group"] for row in rows}),
        "rows_per_domain": domains,
        "rows_per_label": counts,
        "requirements": len({canonical_text(row["principle"]) for row in rows}),
        "membership_digest": actual,
        "digest_pinned": bool(pinned_digest),
        "manifest_digest_present": bool(manifest.get("membership_digest")),
        "split_tag": SPLIT_TAG,
        "split_scope": SPLIT_SCOPE,
        "builder": manifest.get("builder"),
        "source": manifest.get("source"),
    }
    return rows, info


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #


def collect(
    rows: list[dict[str, Any]], judgements: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Group the flat judgement list back onto its rows and score each item."""

    if len(judgements) != len(rows):
        raise SourceError(
            f"{len(judgements)} judgements for {len(rows)} items; the evaluation is "
            "incomplete and must not be scored"
        )
    by_id: dict[str, list[dict[str, Any]]] = {}
    for judgement in judgements:
        by_id.setdefault(str(judgement.get("id")), []).append(judgement)
    scored = []
    for row in rows:
        items = by_id.get(row["id"])
        if not items:
            raise SourceError(f"item {row['id']!r} has no judgement")
        for item in items:
            item.setdefault("label", row["label"])
        scored.append(score_rules.score_item(row, items))
    return scored


def summarize(scored: list[dict[str, Any]], *, metric: str) -> dict[str, Any]:
    return score_rules.summarize(scored, metric=metric)


# --------------------------------------------------------------------------- #
# synthetic rows for the CPU self-checks and the mock scoring path
# --------------------------------------------------------------------------- #

DOMAINS = ("general", "code", "stem", "multilingual")
REQUIREMENTS = (
    "adherence to the stated word count",
    "correctness of the information given",
    "structure and clarity",
    "use of the language the user wrote in",
)


def synthetic_rows(count: int) -> list[dict[str, Any]]:
    """Label-balanced synthetic items: even indices Yes, odd indices No."""

    rows = []
    for index in range(count):
        row = {
            "context": [
                {
                    "role": "user",
                    "content": (
                        f"synthetic request number {index}: please write out in detail how a "
                        "synthetic fixture conversation would look if it were long enough to "
                        "resemble a real one, with enough words in it that a folded comparison "
                        "window of one hundred and twenty letters and digits is filled several "
                        "times over"
                    ),
                }
            ],
            "response": f"synthetic candidate response {index} with some amount of detail",
            "principle": REQUIREMENTS[index % len(REQUIREMENTS)],
            "label": "Yes" if index % 2 == 0 else "No",
            "domain": DOMAINS[index % len(DOMAINS)],
            "language": "english",
        }
        row["group"] = group_key(row["context"])
        row["id"] = row_id(row)
        rows.append(row)
    return rows


def synthetic_judgements(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A deterministic mixture of correct, constant, wrong and malformed."""

    out: list[dict[str, Any]] = []
    for row in rows:
        bucket = int(row["id"][:2], 16) % 4
        if bucket == 0:  # correct
            text = f"The requirement is met.\nVerdict: {row['label']}"
            cost = 12
        elif bucket == 1:  # always Yes
            text = "Verdict: Yes"
            cost = 4
        elif bucket == 2:  # always the wrong label
            text = f"Verdict: {'No' if row['label'] == 'Yes' else 'Yes'}"
            cost = 4
        else:  # malformed, and expensive
            text = "I am not sure whether this requirement is satisfied."
            cost = MAX_NEW_TOKENS
        out.append(
            {
                "id": row["id"],
                "label": row["label"],
                "text": text,
                "cost_tokens": cost,
                "tokens": cost,
                "truncated": bucket == 3,
            }
        )
    return out


def write_synthetic_tier(directory: Path, tier: str, count: int) -> list[dict[str, Any]]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = synthetic_rows(count)
    (directory / f"{tier}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    (directory / f"{tier}.manifest.json").write_text(
        json.dumps(
            {
                "tier": tier,
                "rows": len(rows),
                "membership_digest": splits.keys_digest(row["id"] for row in rows),
                "groups": len({row["group"] for row in rows}),
                "rows_per_label": {
                    label: sum(1 for row in rows if row["label"] == label) for label in LABELS
                },
                "split_tag": SPLIT_TAG,
                "builder": "grade.write_synthetic_tier (synthetic, not a real tier)",
                "source": "synthetic",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return rows


def smoke() -> None:
    import tempfile

    rows = synthetic_rows(8)
    prompt = build_prompt(rows[0])
    body = prompt["messages"][1]["content"]
    for marker in ("### Conversation", "### Response", "### Requirement", "### Task"):
        if marker not in body:
            raise RuntimeError(f"the judge prompt must carry {marker}")
    if rows[0]["response"] not in body or rows[0]["principle"] not in body:
        raise RuntimeError("the response and the requirement must appear in the prompt")
    if str(rows[0]["label"]) in body.replace("Verdict: Yes", "").replace("Verdict: No", ""):
        # 'Yes'/'No' appear only inside the fixed verdict instruction, never as the label
        raise RuntimeError("the prompt must not disclose the reference label")
    if len(prompts_for(rows)) != len(rows):
        raise RuntimeError("every row must produce exactly one prompt")

    scored = collect(rows, synthetic_judgements(rows))
    summary = summarize(scored, metric=FAST_METRIC)
    if not 0.0 <= summary["score"] <= 1.0:
        raise RuntimeError(f"score out of range: {summary}")
    try:
        collect(rows, synthetic_judgements(rows)[:-1])
    except SourceError:
        pass
    else:
        raise RuntimeError("an incomplete evaluation must be refused")

    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        written = write_synthetic_tier(root, FAST_TIER, DEV_ROW_BOUNDS[0])
        loaded, info = load_tier(root, FAST_TIER)
        if len(loaded) != len(written) or not info["manifest_digest_present"]:
            raise RuntimeError(f"round trip failed: {info}")
        if info["rows_per_label"]["Yes"] != info["rows_per_label"]["No"]:
            raise RuntimeError("the fixture tier must be label-balanced")

        for mutate, why in (
            (lambda row: row.update({"response": "an entirely different response"}),
             "an edited row must be refused"),
            (lambda row: row.update({"label": "maybe"}),
             "a row without a usable label must be refused"),
            (lambda row: row.update({"label": "No" if row["label"] == "Yes" else "Yes"}),
             "a flipped label must be refused by the derived id"),
            (lambda row: row.update({"principle": "a different requirement"}),
             "an edited requirement must be refused"),
        ):
            tampered = root / f"tampered-{abs(hash(why)) % 9999}"
            write_synthetic_tier(tampered, FAST_TIER, DEV_ROW_BOUNDS[0])
            path = tampered / f"{FAST_TIER}.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            row = json.loads(lines[0])
            mutate(row)
            lines[0] = json.dumps(row, sort_keys=True)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            try:
                load_tier(tampered, FAST_TIER)
            except SourceError:
                continue
            raise RuntimeError(why)

        short = root / "short"
        write_synthetic_tier(short, FAST_TIER, DEV_ROW_BOUNDS[0])
        short_path = short / f"{FAST_TIER}.jsonl"
        short_path.write_text(
            "\n".join(short_path.read_text(encoding="utf-8").splitlines()[:-30]) + "\n",
            encoding="utf-8",
        )
        try:
            load_tier(short, FAST_TIER)
        except SourceError:
            pass
        else:
            raise RuntimeError("a truncated tier must be refused")
    print(json.dumps({"grade_smoke": "passed", "grader": GRADER_ID}))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    if parser.parse_args().smoke:
        smoke()
