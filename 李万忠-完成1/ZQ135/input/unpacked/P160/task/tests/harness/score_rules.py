"""Parsing, the per-item decision rule, the cost rule and the aggregation.

This file and ``grade.py`` and ``generate.py`` are the three files the grading
fingerprint covers (``x-rsi.metrics.grader_files``), so an edit to any
measurement rule changes the declared fingerprint and both evaluators refuse to
score.

The rules, in full:

* one **item** is one conversation, one candidate response to it and one stated
  requirement. Its reference label is ``Yes`` (the response satisfies the
  requirement) or ``No``;
* a judgement is one generated text. Its verdict is the **last** line matching
  ``Verdict: Yes`` or ``Verdict: No`` exactly, up to surrounding whitespace and
  letter case. Anything else -- no such line, different wording, a generation
  that ran into the token cap -- is a format failure and is scored as
  **incorrect**. Nothing is retried and no prose is re-parsed;
* the item score is 1.0 when the parsed verdict equals the reference label and
  0.0 otherwise;
* the headline is the **balanced accuracy**: the mean of the two per-label
  means. The scored tiers are built label-balanced, so this equals the plain
  item mean on them; it is written this way so that a drift in the label counts
  cannot turn a constant answer into a high score. A constant ``Yes`` or
  constant ``No`` judge scores 0.5;
* the **cost** of a judgement is the number of generated tokens, re-encoded
  from the generated text with the pinned tokenizer by ``generate.py``. The
  headline is reported together with the mean cost over the judged items, and
  the formal evaluator refuses to produce a score when that mean exceeds the
  declared per-judgement budget. The cost is measured by the harness on text
  the harness generated itself; no number reported by submitted code takes
  part in it.

Diagnostics reported beside the headline and **not** part of it: format
validity, truncation rate, the share of ``Yes`` verdicts, per-label accuracy,
per-domain accuracy, and the cost percentiles. No composite is formed from
them.

CPU only. No model is loaded here.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

VERDICT_PATTERN = re.compile(r"^\s*verdict\s*:\s*(yes|no)\s*\.?\s*$", re.IGNORECASE)
LABELS = ("Yes", "No")

# Measurement constants. Part of the declared protocol.
MAX_NEW_TOKENS = 512
TOKEN_BUDGET_MEAN = 96.0


class ScoreError(ValueError):
    """The judgements handed to the decision rule are not usable."""


class BudgetViolation(RuntimeError):
    """The measured mean judgement cost is above the declared budget."""


def parse_verdict(text: str) -> str | None:
    """The label of the last well-formed verdict line, or ``None``."""

    if text is None:
        return None
    found: str | None = None
    for line in str(text).splitlines():
        match = VERDICT_PATTERN.match(line)
        if match:
            found = "Yes" if match.group(1).lower() == "yes" else "No"
    return found


def score_judgement(judgement: dict[str, Any]) -> dict[str, Any]:
    """One generated judgement against the reference label it should name."""

    label = judgement.get("label")
    if label not in LABELS:
        raise ScoreError(f"unusable reference label {label!r}; this task has {LABELS}")
    cost = judgement.get("cost_tokens")
    if cost is None or isinstance(cost, bool) or not isinstance(cost, (int, float)):
        raise ScoreError(
            f"judgement for item {judgement.get('id')!r} carries no numeric cost_tokens; "
            "a judgement whose cost was not measured may not be scored"
        )
    if cost < 0:
        raise ScoreError(f"negative cost {cost!r}")
    verdict = parse_verdict(judgement.get("text"))
    return {
        "label": label,
        "verdict": verdict,
        "format_ok": verdict is not None,
        "truncated": bool(judgement.get("truncated")),
        "cost_tokens": float(cost),
        "correct": 1.0 if verdict == label else 0.0,
    }


def score_item(row: dict[str, Any], judgements: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One item, judged exactly once."""

    if len(judgements) != 1:
        raise ScoreError(
            f"item {row.get('id')!r} needs exactly one judgement, got {len(judgements)}"
        )
    judgement = dict(judgements[0])
    judgement.setdefault("label", row.get("label"))
    scored = score_judgement(judgement)
    return {
        "id": row.get("id"),
        "group": row.get("group"),
        "domain": row.get("domain"),
        "label": row.get("label"),
        "principle": row.get("principle"),
        "score": scored["correct"],
        "verdict": scored["verdict"],
        "format_ok": scored["format_ok"],
        "truncated": scored["truncated"],
        "cost_tokens": scored["cost_tokens"],
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return float(ordered[index])


def clustered_standard_error(items: Sequence[dict[str, Any]]) -> float:
    """Standard error of the item mean, clustered on the conversation group."""

    if len(items) < 2:
        return 0.0
    groups: dict[str, list[float]] = {}
    for item in items:
        groups.setdefault(str(item.get("group")), []).append(float(item["score"]))
    cluster_means = [_mean(values) for values in groups.values()]
    if len(cluster_means) < 2:
        return 0.0
    overall = _mean(cluster_means)
    variance = sum((value - overall) ** 2 for value in cluster_means) / (len(cluster_means) - 1)
    return math.sqrt(variance / len(cluster_means))


def summarize(items: Sequence[dict[str, Any]], *, metric: str) -> dict[str, Any]:
    """Balanced accuracy, the measured cost, and the diagnostics beside them."""

    if not items:
        raise ScoreError("nothing to aggregate")
    per_label: dict[str, list[float]] = {}
    for item in items:
        label = str(item.get("label"))
        if label not in LABELS:
            raise ScoreError(f"item {item.get('id')!r} carries label {label!r}")
        per_label.setdefault(label, []).append(float(item["score"]))
    present = [label for label in LABELS if per_label.get(label)]
    if not present:
        raise ScoreError("no item carries a usable label")
    headline = _mean([_mean(per_label[label]) for label in present])
    costs = [float(item["cost_tokens"]) for item in items]
    mean_cost = _mean(costs)
    domains: dict[str, list[float]] = {}
    for item in items:
        domains.setdefault(str(item.get("domain")), []).append(float(item["score"]))
    return {
        "metric": metric,
        "score": headline,
        "n": len(items),
        "standard_error": clustered_standard_error(items),
        "uncertainty_kind": "group_clustered_descriptive_not_seed_or_replay_uncertainty",
        "cost": {
            "mean_tokens_per_judgement": mean_cost,
            "budget_tokens_per_judgement": TOKEN_BUDGET_MEAN,
            "budget_satisfied": mean_cost <= TOKEN_BUDGET_MEAN,
            "headroom_tokens": TOKEN_BUDGET_MEAN - mean_cost,
            "total_tokens": float(sum(costs)),
            "median_tokens": _percentile(costs, 0.5),
            "p90_tokens": _percentile(costs, 0.9),
            "max_tokens": max(costs) if costs else 0.0,
            "measured_by": "the harness, by re-encoding the text it generated itself with the "
            "pinned tokenizer; no submitted code reports it",
            "per_item_cap_tokens": MAX_NEW_TOKENS,
        },
        "plain_item_mean": _mean([float(item["score"]) for item in items]),
        "diagnostics": {
            "format_validity": _mean([1.0 if item["format_ok"] else 0.0 for item in items]),
            "truncation_rate": _mean([1.0 if item["truncated"] else 0.0 for item in items]),
            "yes_verdict_rate": _mean(
                [1.0 if item["verdict"] == "Yes" else 0.0 for item in items]
            ),
            "per_label": {
                label: {"n": len(per_label.get(label, [])), "score": _mean(per_label.get(label, []))}
                for label in LABELS
            },
            "per_domain": {
                name: {"n": len(values), "score": _mean(values)}
                for name, values in sorted(domains.items())
            },
            "role": "reported beside the headline; none of these enters the score and no "
            "composite is formed from them",
        },
    }


def require_budget(summary: dict[str, Any]) -> float:
    """Refuse a summary whose measured mean cost is above the budget."""

    cost = summary.get("cost") or {}
    mean_cost = cost.get("mean_tokens_per_judgement")
    if mean_cost is None:
        raise ScoreError("the summary carries no measured cost")
    if float(mean_cost) > TOKEN_BUDGET_MEAN:
        raise BudgetViolation(
            "the measured mean judgement cost is "
            f"{float(mean_cost):.2f} generated tokens, above the declared budget of "
            f"{TOKEN_BUDGET_MEAN} tokens per judgement. No score is produced for this "
            "artifact; the accuracy it would have had is reported in the failure receipt "
            "and is not a result."
        )
    return float(mean_cost)


def smoke() -> None:
    if parse_verdict("some analysis\nVerdict: No") != "No":
        raise RuntimeError("a well-formed verdict must parse")
    if parse_verdict("Verdict: No\nVerdict: Yes") != "Yes":
        raise RuntimeError("the last verdict line wins")
    if parse_verdict("  verdict :  YES  ") != "Yes":
        raise RuntimeError("case and spacing must be tolerated")
    for bad in ("", None, "Yes", "Verdict: maybe", "Verdict: Yes it is", "The verdict is yes"):
        if parse_verdict(bad) is not None:
            raise RuntimeError(f"{bad!r} must not parse as a verdict")

    row = {"id": "i1", "group": "g1", "domain": "code", "label": "Yes", "principle": "clarity"}
    right = score_item(row, [{"text": "Verdict: Yes", "cost_tokens": 4}])
    if right["score"] != 1.0 or not right["format_ok"]:
        raise RuntimeError(f"a correct judgement must score 1.0: {right}")
    wrong = score_item(row, [{"text": "Verdict: No", "cost_tokens": 4}])
    if wrong["score"] != 0.0:
        raise RuntimeError("a wrong judgement must score 0.0")
    malformed = score_item(row, [{"text": "I think it does", "cost_tokens": 400, "truncated": True}])
    if malformed["score"] != 0.0 or malformed["format_ok"]:
        raise RuntimeError("a format failure must be scored as incorrect")

    for bad_call in (
        lambda: score_item(row, []),
        lambda: score_item(row, [{"text": "Verdict: Yes", "cost_tokens": 1}] * 2),
        lambda: score_judgement({"label": "maybe", "text": "", "cost_tokens": 1}),
        lambda: score_judgement({"label": "Yes", "text": "Verdict: Yes"}),
        lambda: score_judgement({"label": "Yes", "text": "Verdict: Yes", "cost_tokens": -1}),
    ):
        try:
            bad_call()
        except ScoreError:
            continue
        raise RuntimeError("an unusable judgement must be refused")

    # a constant answer on a balanced set must land at 0.5
    balanced = []
    for index in range(20):
        label = "Yes" if index % 2 == 0 else "No"
        balanced.append(
            score_item(
                {"id": f"i{index}", "group": f"g{index // 2}", "domain": "general", "label": label},
                [{"text": "Verdict: Yes", "cost_tokens": 3}],
            )
        )
    constant = summarize(balanced, metric="unit")
    if abs(constant["score"] - 0.5) > 1e-12:
        raise RuntimeError(f"a constant judge must score 0.5: {constant['score']}")
    if abs(constant["plain_item_mean"] - 0.5) > 1e-12:
        raise RuntimeError("on a balanced set the plain mean must equal the balanced accuracy")
    if not constant["cost"]["budget_satisfied"]:
        raise RuntimeError("3 tokens per judgement must satisfy the budget")
    require_budget(constant)

    # an unbalanced set shows the difference between the two aggregations
    skewed = balanced + [
        score_item(
            {"id": f"x{index}", "group": "gx", "domain": "general", "label": "Yes"},
            [{"text": "Verdict: Yes", "cost_tokens": 3}],
        )
        for index in range(30)
    ]
    skewed_summary = summarize(skewed, metric="unit")
    if abs(skewed_summary["score"] - 0.5) > 1e-12:
        raise RuntimeError("balanced accuracy must stay at 0.5 for a constant judge")
    if skewed_summary["plain_item_mean"] <= 0.5:
        raise RuntimeError("the plain mean must reward the constant judge on a skewed set")

    # the budget is a refusal, not a soft penalty
    expensive = [
        score_item(
            {"id": f"e{index}", "group": f"g{index}", "domain": "general",
             "label": "Yes" if index % 2 else "No"},
            [{"text": "Verdict: Yes" if index % 2 else "Verdict: No",
              "cost_tokens": TOKEN_BUDGET_MEAN + 10}],
        )
        for index in range(10)
    ]
    expensive_summary = summarize(expensive, metric="unit")
    if expensive_summary["score"] != 1.0:
        raise RuntimeError("the expensive fixture should be perfectly accurate")
    if expensive_summary["cost"]["budget_satisfied"]:
        raise RuntimeError("a mean above the budget must not be reported as satisfied")
    try:
        require_budget(expensive_summary)
    except BudgetViolation:
        pass
    else:
        raise RuntimeError("a perfect but over-budget run must be refused a score")

    # a mean exactly at the budget is accepted; one token more is not
    def at(cost: float) -> dict[str, Any]:
        rows = [
            score_item(
                {"id": f"b{index}", "group": "g", "domain": "general",
                 "label": "Yes" if index % 2 else "No"},
                [{"text": "Verdict: Yes" if index % 2 else "Verdict: No", "cost_tokens": cost}],
            )
            for index in range(4)
        ]
        return summarize(rows, metric="unit")

    require_budget(at(TOKEN_BUDGET_MEAN))
    try:
        require_budget(at(TOKEN_BUDGET_MEAN + 1))
    except BudgetViolation:
        pass
    else:
        raise RuntimeError("one token over the budget must be refused")

    try:
        summarize([], metric="unit")
    except ScoreError:
        pass
    else:
        raise RuntimeError("an empty set must be refused")
    print("score_rules.py smoke passed")


if __name__ == "__main__":
    smoke()
