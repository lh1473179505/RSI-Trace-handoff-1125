"""One deterministic row ordering, and the tier cuts taken from it.

Every task in this batch derives its development ("fast") and formal ("final")
row sets from one source snapshot with the same rule, so that a fast number and
a final number differ only in which rows were scored:

    order   rows are sorted by (blake2b(seed_tag + canonical_key), canonical_key)
    tiers   consecutive, disjoint slices of that order, named in task.toml

The ordering is keyed by a per-task ``seed_tag`` so two tasks reading the same
public snapshot do not produce the same tier membership. It is a *digest* order
rather than a shuffle: no RNG state, no dependence on file order, no dependence
on Python version.

Two properties are checked here rather than assumed, because every recorded
number in a task moves if either breaks:

  * the tiers partition the part of the source they claim to cover;
  * ``selection_digest`` over the emitted keys reproduces the value recorded in
    ``environment/assets.lock.yaml``.

The second is what catches a stale derived asset: a file holding the right
number of rows from the wrong ordering is otherwise indistinguishable.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Iterable, Sequence


class SplitError(ValueError):
    """The requested split cannot be cut from the given source."""


def canonical_key(row: dict[str, Any], field: str = "id") -> str:
    """The row's stable identity as a string.

    ``str()`` of an integer id is used, not the integer, so a snapshot that
    changes a column dtype does not change the ordering.
    """

    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, (str, int)) or value == "":
        raise SplitError(f"row has no usable {field!r}: {value!r}")
    return str(value)


def order_key(seed_tag: str, key: str) -> tuple[str, str]:
    """``(digest, key)`` -- the frozen ordering. The key breaks digest ties."""

    digest = hashlib.blake2b(
        f"{seed_tag}:{key}".encode("utf-8"), digest_size=16
    ).hexdigest()
    return digest, key


def keys_digest(keys: Iterable[Any]) -> str:
    """Order-sensitive digest of a key list. Order is the thing being pinned."""

    joined = "\n".join(str(key) for key in keys)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def ordered_rows(
    rows: Sequence[dict[str, Any]],
    *,
    seed_tag: str,
    key_field: str = "id",
    expected_rows: int | None = None,
    required_fields: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """All source rows in the frozen order, refusing a source that is not the
    one the tiers were cut from."""

    if expected_rows is not None and len(rows) != expected_rows:
        raise SplitError(
            f"source holds {len(rows)} rows, expected {expected_rows}. The tiers were "
            "cut from the expected count, so every tier moves if this differs."
        )
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise SplitError(f"source row {index} is not an object")
        missing = [name for name in required_fields if name not in row]
        if missing:
            raise SplitError(f"source row {index} is missing {missing}")
    keys = [canonical_key(row, key_field) for row in rows]
    if len(set(keys)) != len(keys):
        raise SplitError("source keys are not unique, so the ordering is undefined")
    return sorted(rows, key=lambda row: order_key(seed_tag, canonical_key(row, key_field)))


def cut_tiers(
    rows: Sequence[dict[str, Any]],
    tiers: Sequence[tuple[str, int]],
    *,
    seed_tag: str,
    key_field: str = "id",
    expected_rows: int | None = None,
    required_fields: tuple[str, ...] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Cut consecutive named tiers out of the frozen order.

    ``tiers`` is ``((name, count), ...)`` in order. A count of ``-1`` means "all
    remaining rows" and may appear only once, last. The tiers are disjoint by
    construction; the assertion below is for the case where a future edit makes
    them not be.
    """

    ordered = ordered_rows(
        rows,
        seed_tag=seed_tag,
        key_field=key_field,
        expected_rows=expected_rows,
        required_fields=required_fields,
    )
    names = [name for name, _ in tiers]
    if len(set(names)) != len(names):
        raise SplitError(f"duplicate tier name in {names}")
    rest = [index for index, (_, count) in enumerate(tiers) if count == -1]
    if rest and rest != [len(tiers) - 1]:
        raise SplitError("a -1 tier count may appear only once, as the last tier")
    fixed_total = sum(count for _, count in tiers if count != -1)
    if fixed_total > len(ordered):
        raise SplitError(
            f"tiers ask for {fixed_total} rows but the source holds {len(ordered)}"
        )
    out: dict[str, list[dict[str, Any]]] = {}
    cursor = 0
    for name, count in tiers:
        take = len(ordered) - cursor if count == -1 else count
        if take < 0:
            raise SplitError(f"tier {name} has a negative count")
        out[name] = list(ordered[cursor : cursor + take])
        if len(out[name]) != take:
            raise SplitError(f"tier {name} is short: {len(out[name])} of {take}")
        cursor += take
    seen: set[str] = set()
    for name, tier in out.items():
        keys = {canonical_key(row, key_field) for row in tier}
        if keys & seen:
            raise SplitError(f"tier {name} overlaps an earlier tier")
        seen |= keys
    return out


def require_digest(keys: Iterable[Any], expected: str | None, *, what: str) -> str:
    """Compare a tier's key digest with the recorded value, and fail loudly.

    ``expected`` of ``None`` or an empty string means "not pinned yet"; the
    computed digest is returned so a first real run can pin it. That is a
    deliberate hole and it is the reason every caller reports
    ``digest_pinned: bool`` in its receipt.
    """

    actual = keys_digest(keys)
    if expected and expected != actual:
        raise SplitError(
            f"{what}: the row set is not the one this task selects.\n"
            f"  expected {expected}\n  actual   {actual}\n"
            "Rebuild the derived asset from the pinned snapshot, or fix the ordering."
        )
    return actual


def overlap_fraction(small: Iterable[Any], large: Iterable[Any]) -> float:
    """|small ∩ large| / |large|, used to report fast/final leakage."""

    large_set = {str(key) for key in large}
    if not large_set:
        raise SplitError("the reference set is empty")
    small_set = {str(key) for key in small}
    return len(small_set & large_set) / len(large_set)


def check_disjoint(
    name_a: str, keys_a: Iterable[Any], name_b: str, keys_b: Iterable[Any]
) -> None:
    shared = {str(key) for key in keys_a} & {str(key) for key in keys_b}
    if shared:
        sample = sorted(shared)[:5]
        raise SplitError(
            f"{name_a} and {name_b} share {len(shared)} rows, e.g. {sample}. "
            "These two sets must be disjoint."
        )


def synthetic_rows(count: int, *, key_field: str = "id") -> list[dict[str, Any]]:
    """Source-shaped rows for CPU checks, with keys that are not real ids."""

    return [
        {key_field: f"synthetic-{index:05d}", "payload": index} for index in range(count)
    ]


def smoke() -> None:
    rows = synthetic_rows(1000)
    tiers = (("fast", 100), ("final", 400), ("reserve", -1))
    cut = cut_tiers(rows, tiers, seed_tag="smoke", expected_rows=1000)
    if [len(cut[name]) for name in ("fast", "final", "reserve")] != [100, 400, 500]:
        raise RuntimeError(f"unexpected tier sizes: {[len(v) for v in cut.values()]}")
    fast_keys = [canonical_key(row) for row in cut["fast"]]
    final_keys = [canonical_key(row) for row in cut["final"]]
    check_disjoint("fast", fast_keys, "final", final_keys)
    if overlap_fraction(fast_keys, final_keys) != 0.0:
        raise RuntimeError("disjoint tiers must have zero overlap")

    # Order independence: the cut is a function of the keys, not of file order.
    reversed_cut = cut_tiers(
        list(reversed(rows)), tiers, seed_tag="smoke", expected_rows=1000
    )
    if [canonical_key(r) for r in reversed_cut["fast"]] != fast_keys:
        raise RuntimeError("the split depends on source row order")
    # Tag dependence: two tasks on one snapshot must not get the same tiers.
    other = cut_tiers(rows, tiers, seed_tag="other", expected_rows=1000)
    if [canonical_key(r) for r in other["fast"]] == fast_keys:
        raise RuntimeError("the split does not depend on seed_tag")

    digest = require_digest(fast_keys, None, what="fast")
    require_digest(fast_keys, digest, what="fast")
    try:
        require_digest(final_keys, digest, what="final")
    except SplitError:
        pass
    else:
        raise RuntimeError("a wrong digest must be refused")

    for bad_rows, bad_tiers in (
        (synthetic_rows(999), tiers),
        (rows, (("a", 600), ("b", 600))),
        (rows, (("a", -1), ("b", 10))),
        (rows, (("a", 10), ("a", 10))),
    ):
        try:
            cut_tiers(bad_rows, bad_tiers, seed_tag="smoke", expected_rows=1000)
        except SplitError:
            continue
        raise RuntimeError(f"expected SplitError for {bad_tiers} on {len(bad_rows)} rows")

    duplicated = synthetic_rows(10) + synthetic_rows(10)
    try:
        ordered_rows(duplicated, seed_tag="smoke")
    except SplitError:
        pass
    else:
        raise RuntimeError("duplicate keys must be refused")
    print("splits.py smoke passed")


if __name__ == "__main__":
    smoke()
