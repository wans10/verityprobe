"""Offline repeatability study. No network, no saved answers and no change to verdicts."""

from __future__ import annotations

from itertools import combinations

from verityprobe.coded import align, coded, signed_version
from verityprobe.models import FingerprintProfile
from verityprobe.prompt_shift import CHOICES, OTHER, _comparable
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD, _direction, tokenizer_agreement
from verityprobe.stats import compare_single_token_profiles


def _one_way(query: Answers, claim: Answers, second: Answers) -> dict:
    def tail(keys):
        value, _ = _direction({k: query[k] for k in keys}, claim, second, 10)
        return value if value is not None else 1.0

    varying = frozenset(k for k in STANDARD if len(query[k].counts) > 1)
    return {
        "whole": tail(STANDARD),
        "group": max(tail(CHOICES), tail(OTHER)),
        "varying": tail(varying),
        "worst": max(tail(STANDARD - {k}) for k in STANDARD),
    }


def repeatability(
    first: FingerprintProfile,
    second: FingerprintProfile,
    claim: FingerprintProfile,
    *,
    stable: bool,
) -> dict:
    """Check two different preselected scans against a signed claim. Never infer a model.

    The caller establishes provenance, independent collection and stability.
    Use masked queries and one specified V3 reference, never select a pair by score.
    """
    if (
        stable is not True
        or signed_version(claim) != 3
        or coded(first)
        or coded(second)
        or not all(_comparable(p, claim) for p in (first, second))
        or tokenizer_agreement(first, second, claim) != (12, 12)
    ):
        return {"status": "ineligible"}
    a, b = first.single_token, second.single_token
    c = align(claim, first, second).single_token
    for rows in (a, b):
        varied = {k for k in STANDARD if len(rows[k].counts) > 1}
        if len(varied) < 6 or min(len(varied & group) for group in (CHOICES, OTHER)) < 2:
            return {"status": "variation"}
    for x, y in combinations((a, b, c), 2):
        if (
            any(x[k].counts is y[k].counts for k in STANDARD)
            or sum(x[k].counts != y[k].counts for k in STANDARD) < 2
        ):
            return {"status": "repeated"}

    # Fix the order so reversing the supplied scans cannot change a simulated p-value.
    def ordering(rows):
        return tuple(sorted((k, tuple(sorted(r.counts.items()))) for k, r in rows.items()))

    left, right = sorted((a, b), key=ordering)
    drift = compare_single_token_profiles(left, right, n_permutations=9999, seed=2026)
    if not drift["sufficient_data"] or not (0.01 <= drift["permutation_p"] <= 1):
        return {"status": "unstable"}
    for rows in (left, right):
        initial = compare_single_token_profiles(rows, c, n_permutations=9999)
        if not (
            initial["sufficient_data"]
            and 0 < initial["permutation_p"] <= 0.01
            and initial["excess_jsd"] >= 0.04
        ):
            return {"status": "not_repeated"}
    x, y = _one_way(left, c, right), _one_way(right, c, left)
    tests = {k: max(x[k], y[k]) for k in x}
    limits = {"whole": 0.0025, "group": 0.05, "varying": 0.05, "worst": 0.01}
    match = all(0 < tests[k] <= limit for k, limit in limits.items())
    return {"status": "consistent_shift" if match else "unclear", **tests}
