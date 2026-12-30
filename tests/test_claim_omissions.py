"""Cross-check Gemini's experimental screen with allocation and omission enumeration."""

from collections import Counter
from itertools import combinations
from math import comb
from random import Random

import pytest

from benchmarks.claim_omissions import (
    KEYS,
    distribution,
    evaluate,
    local_change,
    passes,
    question,
    robust,
    screen,
)


@pytest.mark.parametrize("size", range(11))
def test_complement_and_ties_against_each_allocation(size):
    pool = [1] * size + [2] * (10 - size)
    observed = Counter()
    for ix in combinations(range(10), 5):
        sample = [pool[i] for i in ix]
        claim = [x for i, x in enumerate(pool) if i not in ix]
        n, hits = question(sample, claim, [1] * 5)
        assert (n, hits) == (min(size, 10 - size), sample.count(1) - max(0, size - 5))
        assert question(claim, sample, [1] * 5) == (n, n - hits)
        observed[hits] += 1
    weights = distribution((n,))
    assert sum(weights) == comb(10, 5)
    assert weights == tuple(observed[k] for k in range(n + 1))


def test_shortcut_matches_explicit_omissions():
    rng = Random(7321)
    outcomes = Counter()
    for _ in range(80):
        sizes = [rng.randrange(6) for _ in KEYS]
        group = [(n, n if rng.random() < 0.5 else rng.randrange(n + 1)) for n in sizes]
        brute = passes(group) and all(
            passes([v for j, v in enumerate(group) if j not in pair])
            for pair in combinations(range(len(group)), 2)
        )
        assert robust(group) == robust(group[::-1]) == brute
        outcomes[passes(group), brute] += 1
    assert set(outcomes) == {(False, False), (True, True), (True, False)}


def test_two_changed_questions_are_not_whole_replacements():
    def panel(symbol):
        return {k: [symbol] * 5 for k in KEYS}

    claim = panel(1)
    peers = [panel(2), panel(3), panel(4)]
    changed = local_change(panel(1), panel(2))
    assert sum(v != claim[k] for k, v in changed.items()) == 2
    assert screen(changed, claim, peers) == (True, False)
    assert screen(panel(1), claim, peers) == (False, False)
    assert screen(panel(2), claim, peers[::-1]) == (True, True)
    with pytest.raises(ValueError):
        screen(claim, claim, peers)
    with pytest.raises(ValueError):
        screen(panel(1), claim, peers[:2])
    with pytest.raises(ValueError):
        question([1] * 4, [1] * 5, [1] * 5)


def test_all_directions_and_determinism_without_network(monkeypatch):
    import socket

    def deny(*args, **kwargs):
        pytest.fail("Attempted provider access")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    out = evaluate(2, 301227)
    assert out == evaluate(2, 301227)
    assert not out["model_requests"] and out["split_reuse"] and out["experimental"]
    records = out["comparisons"]
    assert Counter(row["kind"] for row in records) == dict(
        same=4, partial=12, reverse=6, downgrade=6
    )
    assert all(0 <= row["stable"] <= row["full"] <= row["tests"] == 2 for row in records)
    with pytest.raises(ValueError):
        evaluate(0, 0)
