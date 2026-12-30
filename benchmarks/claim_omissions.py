"""Offline split experiment. No requests, new labels, real verdicts or ID inference."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import comb

from benchmarks.sibling_direction import split
from benchmarks.substitution_plan import EXPERIMENTAL_TIERS
from verityprobe.cross_provider import V3
from verityprobe.library import decode_release
from verityprobe.sibling import STANDARD

N = 5
TOTAL = comb(2 * N, N)
RIVALS = 3
KEYS = sorted(STANDARD)
# Exact integer comparison to 0.01 / 3. No estimated tails or search for a cutoff.
MULTIPLIER = 100 * RIVALS


def question(sample, claim, peer):
    """Freeze the subset before revealing sample / claim labels under the null."""
    if not all(len(side) == N for side in (sample, claim, peer)):
        raise ValueError("Expected three five-observation groups")
    pool = Counter(sample) + Counter(claim)
    guide = Counter(peer)
    favored = {word for word, n in pool.items() if 2 * guide[word] > n}
    hits = sum(x in favored for x in sample)
    size = sum(pool[x] for x in favored)
    # If size > 5, subtract the unavoidable hits. The remaining random score has
    # the same distribution as drawing from a set of 10-size marked positions.
    return min(size, 2 * N - size), hits - max(0, size - N)


@lru_cache(maxsize=8192)
def distribution(sizes: tuple[int, ...]) -> tuple[int, ...]:
    """Convolve counts of allocations. Each prompt contributes C(10,5) assignments."""
    if not sizes:
        return (1,)
    size = sizes[-1]
    if type(size) is not int or not 0 <= size <= N:
        raise ValueError("Invalid marked set")
    prior = distribution(sizes[:-1])
    out = [0] * (len(prior) + size)
    for j in range(size + 1):
        ways = comb(size, j) * comb(2 * N - size, N - j)
        for i, n in enumerate(prior):
            out[i + j] += ways * n
    return tuple(out)


def passes(records):
    observed = sum(x for _, x in records)
    sizes = tuple(sorted(s for s, _ in records if s))
    tail = sum(distribution(sizes)[observed:])
    return MULTIPLIER * tail <= TOTAL ** len(sizes)


def robust(records):
    """For a fixed pair of sizes only the largest removed score needs testing."""
    if not passes(records):
        return False
    largest = {}
    for (s, x), (t, y) in combinations(records, 2):
        pair = (min(s, t), max(s, t))
        largest[pair] = max(largest.get(pair, 0), x + y)
    sizes = sorted(s for s, _ in records)
    observed = sum(x for _, x in records)
    for (s, t), loss in sorted(largest.items(), key=lambda p: -p[1]):
        kept = sizes.copy()
        kept.remove(s)
        kept.remove(t)
        random_sizes = tuple(k for k in kept if k)
        tail = sum(distribution(random_sizes)[observed - loss :])
        if MULTIPLIER * tail > TOTAL ** len(random_sizes):
            return False
    return True


def screen(sample, claim, alternatives):
    if len(alternatives) != RIVALS or any(
        set(v) != STANDARD for v in [sample, claim, *alternatives]
    ):
        raise ValueError("Incomplete screen")
    if len({id(v) for v in [sample, claim, *alternatives]}) != 5:
        raise ValueError("Reused panel")
    raw = False
    for peer in alternatives:
        records = [question(sample[k], claim[k], peer[k]) for k in KEYS]
        if passes(records):
            raw = True
            if robust(records):
                return True, True
    return raw, False


def local_change(clean, other):
    def shift(k):
        return sum((Counter(clean[k]) - Counter(other[k])).values())

    keys = sorted(KEYS, key=shift, reverse=True)[:2]
    if shift(keys[-1]) == 0:
        raise ValueError("Cannot change two distinct questions")
    return {**clean, **{k: other[k] for k in keys}}


def evaluate(rounds, seed):
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Expected positive rounds")
    release = decode_release(V3.read_bytes())
    names = EXPERIMENTAL_TIERS["gemini"]
    refs = {p.model_id: p for p in release.profiles if p.provider == "gemini"}
    if release.version != 3 or set(refs) != set(names) or len(refs) != 4:
        raise ValueError("Expected all four V3 Gemini references")
    rng = random.Random(seed)
    counts = {}

    def record(source, claim, kind, result):
        key = (source, claim, kind)
        entry = counts.setdefault(
            key, dict(source=source, claim=claim, kind=kind, tests=0, full=0, stable=0)
        )
        entry["tests"] += 1
        entry["full"] += int(result[0])
        entry["stable"] += int(result[1])

    for _ in range(rounds):
        panels = {k: split(refs[k], rng) for k in names}
        for i, claim in enumerate(names):
            ref, clean = panels[claim]
            peers = [panels[k][0] for k in names if k != claim]
            record(claim, claim, "same", screen(clean, ref, peers))
            for j, source in enumerate(names):
                if i == j:
                    continue
                sample = panels[source][1]
                record(
                    source, claim, "downgrade" if i < j else "reverse", screen(sample, ref, peers)
                )
                record(source, claim, "partial", screen(local_change(clean, sample), ref, peers))
    return dict(
        experimental=True,
        split_reuse=True,
        rounds=rounds,
        seed=seed,
        model_requests=0,
        comparisons=list(counts.values()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=301227)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.rounds, args.seed), sort_keys=True, indent=2))
