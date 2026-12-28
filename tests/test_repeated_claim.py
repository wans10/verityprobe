"""Non-production repeat controls use ordinal references and blinded metrics."""

from dataclasses import replace
from itertools import permutations

import pytest

from benchmarks.repeated_claim import Comparison, Round, review, simulate


def series(n=4):
    return [
        Round(
            i,
            (
                Comparison(0.25 + i / 100, 0.002, 0.008),
                Comparison(0.10, 0.3, 0.4),
                Comparison(0.2, 0.004, 0.04),
                Comparison(0.17, 0.02, 0.1),
            ),
            True,
            4,
            5,
        )
        for i in range(n)
    ]


def modify(row, i, **fields):
    scores = list(row.comparisons)
    scores[i] = replace(scores[i], **fields)
    return replace(row, comparisons=tuple(scores))


def test_repeat_not_selected_by_reference_order():
    for order in permutations(range(4)):
        rows = [replace(r, comparisons=tuple(r.comparisons[i] for i in order)) for r in series()]
        assert review(rows, order.index(0)) == "recurring"
        assert review(rows[::-1], order.index(0)) == "recurring"
        assert review(rows, order.index(1)) == "not_repeated"


def test_all_rounds_count_including_failed_or_disagreeing_observations():
    rows = series()
    rows[0] = modify(rows[0], 0, overall_p=0.3)
    assert review(rows, 0) == "recurring"
    assert review(rows[:3], 0) == "not_repeated"
    assert review([modify(rows[0], 3, distance=0.09), *rows[1:]], 0) == "unclear"
    assert review([modify(rows[0], 3, distance=0.10), *rows[1:]], 0) == "unclear"
    assert review([modify(rows[0], 1, overall_p=0.0001), *rows[1:]], 0) == "unclear"
    assert review([modify(rows[0], 1, distance=0.16), *rows[1:]], 0) == "unclear"
    assert review([replace(rows[0], complete=False), *rows[1:]], 0) == "unavailable"
    assert review([modify(r, 0, overall_p=0.003) for r in rows[1:]], 0) == "recurring"
    assert review([modify(r, 0, overall_p=0.003) for r in rows], 0) == "not_repeated"


@pytest.mark.parametrize("bad", [0, -1, 1.1, float("nan"), float("inf"), None, True, "0.002"])
def test_invalid_metric(bad):
    rows = series()
    for field in ("overall_p", "varying_p", "distance"):
        assert review([modify(rows[0], 3, **{field: bad}), *rows[1:]], 0) == "unavailable"


def test_reject_reused_records_and_missing_references():
    rows = series()
    assert review(rows[:2], 0) == review(series(5), 0) == "unavailable"
    assert review([rows[0], *rows[:3]], 0) == "unavailable"
    assert review([replace(rows[1], scan=10), *rows[1:]], 0) == "unavailable"
    assert (
        review([replace(rows[0], comparisons=rows[0].comparisons[:-1]), *rows[1:]], 0)
        == "unavailable"
    )
    assert review(rows, True) == review(rows, -1) == "unavailable"


def test_control_denominators_and_determinism():
    s = simulate(1, 2026)
    assert s == simulate(1, 2026) and s["synthetic"] and s["requests"] == 0
    for name, row in s["totals"].items():
        assert sum(row.values()) == (36 if name.startswith("other_") else 12)
    with pytest.raises(ValueError):
        simulate(0, 2026)
