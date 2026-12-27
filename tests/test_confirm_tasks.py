"""Regression checks for fresh paired validation. No provider calls."""

from dataclasses import replace
from itertools import product

import pytest

from benchmarks.confirm_tasks import (
    ARMS,
    EXPLICIT,
    Observation,
    compare_four,
    format_changes,
    panel,
)
from verityprobe.probes.reasoning_tasks import SUFFIX, candidates


def test_same_queue_inputs_and_balanced_order():
    rows = panel("claude")
    lookup = {(r.name, r.variant): r for r in rows}
    assert len(lookup) == len(rows) == 8
    for i in range(4):
        base, explicit = (lookup[k, i] for k in ARMS["claude"])
        assert base.prompt.endswith(SUFFIX) and explicit.prompt.endswith(EXPLICIT)
        assert base.prompt.removesuffix(SUFFIX) == explicit.prompt.removesuffix(EXPLICIT)
        assert base.answer == explicit.answer
    assert [t.name for t in rows[:4]].count("original") == 2
    assert all(
        a.variant == b.variant and a.name != b.name for a, b in zip(rows[:4], rows[4:], strict=True)
    )


def test_prior_exclusion_and_fresh_ledgers():
    old = {
        x.prompt.removesuffix(SUFFIX)
        for seed in [20261225, "vendor-01", "compact-01", "transfer-01"]
        for x in candidates(seed)
    }
    for family in ARMS:
        tasks = panel(family)
        assert not old.intersection(
            t.prompt.removesuffix(SUFFIX).removesuffix(EXPLICIT) for t in tasks
        )
        assert tasks == panel(family)
    assert len({t.answer for t in panel("gemini")}) == 8
    with pytest.raises(ValueError):
        panel("unknown")


def test_each_missing_invalid_or_shifted_question_blocks_confirmation():
    a, b = Observation(120, 99, True), Observation(120, 49, False)
    pairs = dict.fromkeys(range(4), (a, b))
    assert compare_four(pairs)["usage"] == "reproduced"
    assert compare_four(dict.fromkeys(range(4), (b, a)))["usage"] == "reversed"
    for i in range(4):
        for invalid in [(a, None), (None, b), (replace(a, inputs=121), b)]:
            result = compare_four({**pairs, i: invalid})
            assert result["eligible"] == 3
            assert result["usage"] == "incomplete" and result["cross_check"] == "withhold"
        assert compare_four({**pairs, i: (replace(a, output=98), b)})["usage"] == "overlap"
        # All same-question ratios remain high, but the two ranges overlap.
        wide = replace(a, output=300), replace(b, output=120)
        assert compare_four({**pairs, i: wide})["usage"] == "overlap"


def test_correctness_does_not_relabel_the_measurements():
    for flags in product((False, True), repeat=8):
        pairs = {
            i: (Observation(200, 100, flags[i]), Observation(200, 40, flags[i + 4]))
            for i in range(4)
        }
        r = compare_four(pairs)
        assert r["usage"] == "reproduced"
        left = {i for i in range(4) if flags[i]}
        right = {i for i in range(4) if flags[i + 4]}
        assert r["left_only_correct"] == len(left - right)
        assert r["right_only_correct"] == len(right - left)
        expected = (
            "mixed_outcomes"
            if left - right and right - left
            else "shorter_more_correct"
            if right - left
            else "longer_more_correct"
            if len(left - right) >= 2
            else "usage_only"
        )
        assert r["cross_check"] == expected


def test_format_gain_is_paired_and_does_not_count_as_correctness():
    a = dict(enumerate("CTIW"))
    b = dict(enumerate("IWTC"))
    assert format_changes(a, b) == {
        "valid_before": 2,
        "valid_after": 2,
        "gained": 1,
        "lost": 1,
        "truncated_before": 1,
        "truncated_after": 1,
    }
    for bad in [{}, {**a, 4: "I"}, {**a, 0: "other"}, {True: "C", 0: "W", 2: "C", 3: "I"}]:
        with pytest.raises(ValueError):
            format_changes(bad, b)
    with pytest.raises(ValueError):
        compare_four({0: (None, None)})
    with pytest.raises(ValueError):
        compare_four(dict.fromkeys(range(4), (False, True)))


@pytest.mark.parametrize(
    "args", [(True, 10, False), (0, 1, True), (1, 2049, True), (1, 1, 1), (1, False, True)]
)
def test_bad_measurements(args):
    with pytest.raises(ValueError):
        Observation(*args)
