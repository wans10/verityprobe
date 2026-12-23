"""Validate the rejected offline experiment separately from live identification."""

from itertools import combinations, product
from types import SimpleNamespace

import pytest

from benchmarks import id_availability as experiment
from verityprobe.models import SingleTokenDistribution


@pytest.mark.parametrize("sizes", [(2, 2, 2), (1, 2, 4), (3, 1, 3, 2)])
def test_occupancy_against_enumeration(sizes):
    indices = [i for i, n in enumerate(sizes) for _ in range(n)]
    for missing in range(len(indices) + 1):
        touched = [len(set(draw)) for draw in combinations(indices, missing)]
        for limit in range(len(sizes) + 1):
            expected = sum(v <= limit for v in touched) / len(touched)
            assert experiment._occupancy_tail(sizes, missing, limit) == pytest.approx(expected)


@pytest.mark.parametrize(
    "rows",
    [
        [(1, 3, 0, 2), (2, 2, 1, 0)],
        [(3, 1, 3, 0), (2, 1, 2, 1), (3, 2, 3, 0)],
        [(3, 2, 3, 2), (1, 3, 0, 0)],
        [(2, 3, 1, 1), (2, 2, 1, 0), (1, 2, 0, 1)],
    ],
)
def test_rate_against_every_allocation(rows):
    draws = [[sum(c) for c in combinations([1] * n + [0] * m, x + y)] for n, m, x, y in rows]
    totals = list(map(sum, product(*draws)))
    observed = sum(x for n, m, x, y in rows)
    tail = min(sum(t <= observed for t in totals), sum(t >= observed for t in totals))
    expected = min(1, 2 * tail / len(totals))
    assert experiment._rate_tail(rows) == pytest.approx(expected)
    assert experiment._rate_tail([(m, n, y, x) for n, m, x, y in rows]) == pytest.approx(expected)


def trial(losses, n=10):
    return SimpleNamespace(
        single_token={
            str(i): SingleTokenDistribution(
                probe_id=str(i), total_trials=n, error_count=k, counts={"x": n - k} if k < n else {}
            )
            for i, k in enumerate(losses)
        }
    )


def test_missing_whole_prompts_and_balanced_or_oversized_panels():
    target, ref = trial([10, 10, 10] + [0] * 15), trial([0] * 18)
    a, b = target.single_token, ref.single_token
    e = experiment.availability_evidence(a, b)
    assert e["side"] == "target" and e["missing"] == 30 and e["affected"] == 3
    assert experiment.availability_evidence(b, a) == {**e, "side": "reference"}
    assert experiment.availability_evidence(a, a) is None
    assert experiment.availability_evidence(a, {}) is None
    assert experiment.availability_evidence(a, trial([0] * 18, 100).single_token) is None
    assert (
        experiment.availability_evidence(trial([1] * 65).single_token, trial([0] * 65).single_token)
        is None
    )
    assert experiment.would_withhold(target, ref, SimpleNamespace(valid_rate_gap=0.05))
    for gap in (None, 0, 0.0499):
        assert not experiment.would_withhold(target, ref, SimpleNamespace(valid_rate_gap=gap))
    for k in (1, 2):
        less = trial([10] * k + [0] * (18 - k))
        assert not experiment.would_withhold(less, ref, SimpleNamespace(valid_rate_gap=0.1))
    with pytest.raises(ValueError):
        experiment.loss_controls("standard", 0)
