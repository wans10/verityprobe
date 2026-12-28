"""Offline research on fixed claims. Never change a verdict or contact a model."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from benchmarks.direct_substitution import _draw
from verityprobe.cross_provider import V3
from verityprobe.family_review import MAX_DISTANCE
from verityprobe.library import decode_release
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.retest_contrast import Comparison as Comparison
from verityprobe.retest_contrast import comparisons
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD


@dataclass(frozen=True)
class Round:
    """Ordinal 0 through 3 always refers to the same reference across the panel."""

    scan: int
    comparisons: tuple[Comparison, ...]
    complete: bool
    varying_choices: int
    varying_other: int


def _usable(r: Round) -> bool:
    x, y = r.varying_choices, r.varying_other
    return (
        type(r.scan) is int
        and r.scan >= 0
        and r.complete is True
        and len(r.comparisons) == 4
        and type(x) is int
        and type(y) is int
        and 3 <= x <= 9
        and 3 <= y <= 9
        and x + y >= 8
        and all(
            type(v) in (int, float) and 0 < v <= 1
            for row in r.comparisons
            for v in (row.distance, row.overall_p, row.varying_p)
        )
    )


def review(rounds: list[Round], claim: int) -> str:
    """One prespecified batch of three or four observations. No subset search."""
    n = len(rounds)
    if (
        type(claim) is not int
        or claim not in range(4)
        or n not in (3, 4)
        or not all(_usable(r) for r in rounds)
        or len({r.scan for r in rounds}) != n
        or len({r.comparisons for r in rounds}) != n
    ):
        return "unavailable"
    # At least three affected observations. Under the partial null, at
    # least n-2 nulls remain. Use a union bound, never multiply p-values.
    if (
        sum(
            r.comparisons[claim].overall_p <= 0.005 / (n - 2)
            and r.comparisons[claim].varying_p <= 0.01
            for r in rounds
        )
        < 3
    ):
        return "not_repeated"
    leaders = set()
    for r in rounds:
        first, second, *_ = sorted(range(4), key=lambda i: r.comparisons[i].distance)
        near = r.comparisons[first]
        if (
            first == claim
            or near.distance > MAX_DISTANCE
            or near.overall_p < 0.01
            or r.comparisons[second].distance - near.distance <= 1e-12
        ):
            return "unclear"
        leaders.add(first)
    return "recurring" if len(leaders) == 1 else "unclear"


def measure(scan: int, rows: Answers, refs: list[Answers]) -> Round:
    varied = frozenset(k for k in STANDARD if len(rows[k].counts) > 1)
    return Round(scan, comparisons(rows, refs), True, len(CHOICES & varied), len(OTHER & varied))


def simulate(rounds: int, seed: int) -> dict:
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Use a positive number of batches")
    rng = Random(seed)
    families = defaultdict(list)
    for p in sorted(decode_release(V3.read_bytes()).profiles, key=lambda p: p.model_id):
        families[p.family].append(p.single_token)
    totals = defaultdict(Counter)
    for _ in range(rounds):
        for family in families.values():
            refs = [_draw(p, rng, 1) for p in family]
            for i, p in enumerate(family):
                # Change the same two prompts in every observation. A systematic
                # local change can otherwise look like a persistent whole swap.
                keys = rng.sample(sorted(STANDARD), 2)
                real, partial, concentrated = [], [], []
                for scan in range(4):
                    query = _draw(p, rng, 1)
                    other = _draw(family[(i + 1) % 4], rng, 1)
                    real.append(measure(scan, query, refs))
                    partial.append(measure(scan, {**query, **{k: other[k] for k in keys}}, refs))
                    concentrated.append(measure(scan, _draw(p, rng, 2), refs))
                for n in (3, 4):
                    for name, panel in [
                        ("same", real),
                        ("two_changed", partial),
                        ("concentrated", concentrated),
                    ]:
                        totals[f"{name}_{n}"][review(panel[:n], i)] += 1
                    for j in range(4):
                        if i != j:
                            totals[f"other_{n}"][review(real[:n], j)] += 1
    return dict(seed=seed, batches=rounds, synthetic=True, requests=0, totals=dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42703)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(simulate(args.rounds, args.seed), sort_keys=True, indent=2))
