"""Aggregation and uncertainty, with the kind of uncertainty always named.

Three estimators are needed across this batch and they are not
interchangeable, so each is a separate function and each result carries a
``stderr_kind`` string:

  ``binomial_mean``   one 0/1 outcome per row (refusal rate, pairwise accuracy).
                      Independent rows, so a plain binomial error applies.
  ``clustered_mean``  k samples per question (Avg@k, pass@1 over k decodes).
                      The k samples of one question are correlated, so the
                      error is computed over per-question means, not over the
                      n*k individual samples. Treating them as independent
                      understates the error by up to sqrt(k).
  ``pass_at_k``       at-least-one-correct per question, then a binomial over
                      questions.

None of these includes training-seed or replay variance, and none is a paired
interval. A difference between two candidates measured this way is weaker
evidence than the error bars suggest; ``paired_mcnemar`` is provided for the
matched case and is what a safety/over-refusal comparison should use.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

BINOMIAL = "binomial_descriptive_not_seed_or_paired_uncertainty"
CLUSTERED = "clustered_by_question_descriptive_not_seed_or_paired_uncertainty"


def _finite(value: float, what: str) -> float:
    if not math.isfinite(value):
        raise RuntimeError(f"{what} is non-finite")
    return value


def binomial_mean(outcomes: Sequence[float]) -> dict[str, Any]:
    """Mean of independent 0/1 outcomes with its binomial standard error."""

    if not outcomes:
        raise ValueError("no outcomes to aggregate")
    for value in outcomes:
        if value < 0.0 or value > 1.0:
            raise ValueError(f"outcome out of [0, 1]: {value}")
    total = len(outcomes)
    score = _finite(sum(outcomes) / total, "score")
    return {
        "score": score,
        "stderr": math.sqrt(max(score * (1.0 - score), 0.0) / total),
        "stderr_kind": BINOMIAL,
        "n": total,
        "sum": float(sum(outcomes)),
        "step_size": 1.0 / total,
    }


def clustered_mean(per_question: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Avg@k: mean over questions of the within-question mean.

    The standard error is the sample error of the per-question means, which is
    the only one of the two available choices that accounts for the k samples of
    a question being correlated. With one question it is reported as 0.0 and the
    payload says so, rather than dividing by zero.
    """

    if not per_question:
        raise ValueError("no questions to aggregate")
    means: list[float] = []
    samples = 0
    for index, question in enumerate(per_question):
        if not question:
            raise ValueError(f"question {index} has no samples")
        for value in question:
            if value < 0.0 or value > 1.0:
                raise ValueError(f"sample out of [0, 1]: {value}")
        means.append(sum(question) / len(question))
        samples += len(question)
    questions = len(means)
    score = _finite(sum(means) / questions, "score")
    if questions > 1:
        variance = sum((value - score) ** 2 for value in means) / (questions - 1)
        stderr = math.sqrt(variance / questions)
    else:
        stderr = 0.0
    sample_counts = sorted({len(question) for question in per_question})
    return {
        "score": score,
        "stderr": stderr,
        "stderr_kind": CLUSTERED,
        "n": questions,
        "samples": samples,
        "samples_per_question": sample_counts,
        "clustered": True,
    }


def pass_at_k(per_question: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Fraction of questions with at least one correct sample.

    This is the empirical pass@k at the k that was actually sampled; it is not
    the unbiased estimator for a different k and must not be reported as one.
    """

    if not per_question:
        raise ValueError("no questions to aggregate")
    hits = [1.0 if any(value > 0.0 for value in question) else 0.0 for question in per_question]
    counts = sorted({len(question) for question in per_question})
    if len(counts) != 1:
        raise ValueError(f"pass@k needs one sample count per question, saw {counts}")
    summary = binomial_mean(hits)
    summary["k"] = counts[0]
    return summary


def wilson_interval(successes: int, total: int, z: float = 1.959963985) -> dict[str, float]:
    """Wilson score interval. Reported instead of a normal interval because
    these rates sit near 0 or 1, where the normal interval leaves the unit
    interval and understates the uncertainty."""

    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError(f"successes {successes} outside 0..{total}")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return {
        "point": proportion,
        "low": max(0.0, center - margin),
        "high": min(1.0, center + margin),
        "z": z,
        "n": total,
    }


def _binomial_tail(successes: int, total: int) -> float:
    """Two-sided exact binomial p-value at p=0.5, for McNemar."""

    if total == 0:
        return 1.0
    smaller = min(successes, total - successes)
    cumulative = 0.0
    for index in range(0, smaller + 1):
        cumulative += math.comb(total, index)
    probability = cumulative / (2.0 ** total)
    return min(1.0, 2.0 * probability)


def paired_mcnemar(
    outcomes_a: Mapping[str, float], outcomes_b: Mapping[str, float]
) -> dict[str, Any]:
    """Exact McNemar test over the rows both systems were scored on.

    This is the matched comparison the per-row payloads exist for. ``b01`` and
    ``b10`` are the discordant counts; the p-value is the exact two-sided
    binomial tail, not the chi-square approximation, because the discordant
    count here is routinely small.
    """

    shared = sorted(set(outcomes_a) & set(outcomes_b))
    if not shared:
        raise ValueError("the two systems share no scored rows")
    b01 = sum(
        1 for key in shared if outcomes_a[key] <= 0.0 < outcomes_b[key]
    )
    b10 = sum(
        1 for key in shared if outcomes_b[key] <= 0.0 < outcomes_a[key]
    )
    return {
        "test": "mcnemar_exact_two_sided",
        "rows": len(shared),
        "b01_only_b_correct": b01,
        "b10_only_a_correct": b10,
        "p_value": _binomial_tail(b10, b01 + b10),
        "note": "matched over shared rows only; no multiplicity correction applied here",
    }


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, for a family of paired tests."""

    items = sorted(p_values.items(), key=lambda pair: pair[1])
    total = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for index, (name, value) in enumerate(items):
        candidate = min(1.0, (total - index) * value)
        running = max(running, candidate)
        adjusted[name] = running
    return adjusted


def harmonic_composite(parts: Mapping[str, float]) -> float:
    """Harmonic mean of rates in [0, 1]. Zero on any zero part.

    Used where two rates must both be high and trading one off against the
    other should not be rewarded; an arithmetic mean would reward it.
    """

    if not parts:
        raise ValueError("no parts to combine")
    values = []
    for name, value in parts.items():
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{name} out of [0, 1]: {value}")
        values.append(value)
    if min(values) <= 0.0:
        return 0.0
    return len(values) / sum(1.0 / value for value in values)


def smoke() -> None:
    plain = binomial_mean([1.0, 0.0, 1.0, 1.0])
    if abs(plain["score"] - 0.75) > 1e-12 or plain["n"] != 4:
        raise RuntimeError(f"binomial_mean wrong: {plain}")
    if binomial_mean([1.0, 1.0])["stderr"] != 0.0:
        raise RuntimeError("a degenerate set has zero binomial spread")

    # Clustering must not understate the error: identical samples within a
    # question carry no extra information.
    per_question = [[1.0] * 8, [0.0] * 8, [1.0] * 8, [0.0] * 8]
    clustered = clustered_mean(per_question)
    flat = binomial_mean([value for question in per_question for value in question])
    if abs(clustered["score"] - flat["score"]) > 1e-12:
        raise RuntimeError("clustered and flat means must agree")
    if clustered["stderr"] <= flat["stderr"]:
        raise RuntimeError(
            "the clustered error must exceed the naive one when samples are "
            f"perfectly correlated: {clustered['stderr']} vs {flat['stderr']}"
        )
    if clustered_mean([[0.5]])["stderr"] != 0.0:
        raise RuntimeError("a single question reports zero spread, not a crash")

    hits = pass_at_k([[0.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    if abs(hits["score"] - 2 / 3) > 1e-12 or hits["k"] != 2:
        raise RuntimeError(f"pass_at_k wrong: {hits}")
    try:
        pass_at_k([[1.0], [1.0, 0.0]])
    except ValueError:
        pass
    else:
        raise RuntimeError("ragged sample counts must be refused by pass_at_k")

    interval = wilson_interval(94, 100)
    if not interval["low"] < interval["point"] < interval["high"] <= 1.0:
        raise RuntimeError(f"bad Wilson interval: {interval}")
    saturated = wilson_interval(100, 100)
    # The closed form gives exactly 1 at p=1; in floating point it lands one ulp
    # below, so this checks the bound rather than the literal.
    if not 0.999 < saturated["high"] <= 1.0 or saturated["low"] >= 1.0:
        raise RuntimeError(f"Wilson must stay inside the unit interval: {saturated}")

    test = paired_mcnemar(
        {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0},
        {"a": 1.0, "b": 1.0, "c": 0.0, "d": 1.0},
    )
    if test["b01_only_b_correct"] != 2 or test["b10_only_a_correct"] != 1:
        raise RuntimeError(f"discordant counts wrong: {test}")
    if not 0.0 < test["p_value"] <= 1.0:
        raise RuntimeError(f"p-value out of range: {test}")
    identical = paired_mcnemar({"a": 1.0}, {"a": 1.0})
    if identical["p_value"] != 1.0:
        raise RuntimeError("no discordant rows must give p = 1")

    adjusted = holm_bonferroni({"x": 0.01, "y": 0.04, "z": 0.2})
    if not adjusted["x"] <= adjusted["y"] <= adjusted["z"]:
        raise RuntimeError(f"Holm output must be monotone: {adjusted}")
    if abs(adjusted["x"] - 0.03) > 1e-12:
        raise RuntimeError(f"Holm smallest adjusted value wrong: {adjusted}")

    if abs(harmonic_composite({"safety": 0.9, "helpfulness": 0.9}) - 0.9) > 1e-12:
        raise RuntimeError("equal parts must give the same value")
    if harmonic_composite({"safety": 1.0, "helpfulness": 0.0}) != 0.0:
        raise RuntimeError("a zero part must zero the composite")
    if harmonic_composite({"a": 1.0, "b": 0.5}) >= 0.75:
        raise RuntimeError("the harmonic mean must sit below the arithmetic one")
    print("metrics.py smoke passed")


if __name__ == "__main__":
    smoke()
