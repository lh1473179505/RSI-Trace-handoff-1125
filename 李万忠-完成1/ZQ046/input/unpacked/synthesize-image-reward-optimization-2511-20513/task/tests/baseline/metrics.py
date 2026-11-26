"""Deterministic per-user pairwise preference metrics."""
import math


def _average_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = (position + end - 1) / 2.0 + 1.0
        for index in order[position:end]:
            ranks[index] = average
        position = end
    return ranks


def spearman(left, right):
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    a, b = _average_ranks(left), _average_ranks(right)
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
    den_b = math.sqrt(sum((y - mean_b) ** 2 for y in b))
    if den_a == 0.0 or den_b == 0.0:
        return 0.0
    return num / (den_a * den_b)


def score_prompt(ranks, scores):
    """Return (correct_pair_mass, pair_count, spearman, top1)."""
    if len(ranks) != len(scores):
        raise ValueError("scores must align with the ranking")
    correct, total = 0.0, 0
    for left in range(len(ranks)):
        for right in range(left + 1, len(ranks)):
            total += 1
            if scores[left] > scores[right]:
                correct += 1.0 if ranks[left] < ranks[right] else 0.0
            elif scores[left] < scores[right]:
                correct += 1.0 if ranks[left] > ranks[right] else 0.0
            else:
                correct += 0.5
    best = min(range(len(ranks)), key=lambda i: ranks[i])
    prediction = max(range(len(scores)), key=lambda i: scores[i])
    rho = spearman(ranks, [-value for value in scores])
    return correct, total, rho, 1.0 if prediction == best else 0.0


def evaluate_user(records, score_rows, user):
    correct = total = 0.0
    rhos, top1 = [], []
    for record, scores in zip(records, score_rows):
        c, n, rho, hit = score_prompt(record["rankings"][user], scores)
        correct += c
        total += n
        rhos.append(rho)
        top1.append(hit)
    if not records:
        raise ValueError("empty evaluation split")
    return {"prompts": len(records), "pairs": int(total),
            "binary_accuracy": correct / total if total else 0.0,
            "srcc": sum(rhos) / len(rhos),
            "top1": sum(top1) / len(top1)}


def evaluate_users(records, score_rows_by_user, users):
    per_user = {user: evaluate_user(records, score_rows_by_user[user], user)
                for user in users}
    return per_user, {
        "binary_accuracy": sum(row["binary_accuracy"] for row in per_user.values()) / len(users),
        "srcc": sum(row["srcc"] for row in per_user.values()) / len(users),
        "top1": sum(row["top1"] for row in per_user.values()) / len(users),
    }
