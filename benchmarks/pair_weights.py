"""Offline experiment on signed V2 counts. Does not replace the client's exact test."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from math import comb, log1p

from verityprobe.library import BUNDLED, decode_release
from verityprobe.pair_id import MIN_SEPARATION, separation
from verityprobe.sibling import LIMIT, STANDARD, _allocations, paired_evidence

METHODS = ("original", "linear", "smooth", "bounded")
SEED = 8310451


def _weight(method, prior, pooled):
    if method == "original":
        return round(8 * log1p(2 * prior / pooled))
    if method == "linear":
        return 2 * prior - pooled
    if method == "smooth":
        return round(8 * log1p((2 * prior + 1) / pooled))
    if method == "bounded":
        return round(8 * (2 * prior - pooled) / (2 * prior + pooled + 2))
    raise ValueError("unknown method")


def _table(q, base, near, method, n):
    result = {}
    for pid in sorted(STANDARD):
        x, y, z = (a[pid].counts for a in (q, base, near))
        bins = Counter()
        observed = 0
        for word, total in (Counter(x) + Counter(y)).items():
            weight = _weight(method, z.get(word, 0), total)
            observed += weight * x.get(word, 0)
            bins[weight] += total
        if len(bins) > 1:
            result[pid] = (observed, _allocations(tuple(sorted(bins.items())), n))
    return result


@lru_cache(maxsize=2048)
def _merge(signature):
    if not signature:
        return ((0, 1),)
    result = Counter()
    for left, mass in _merge(signature[:-1]):
        for right, count in signature[-1]:
            result[left + right] += mass * count
    return tuple(result.items())


def _tail(table, n, omit=None):
    entries = [v for k, v in table.items() if k != omit]
    if len(entries) < 3:
        return None
    total = sum(s for s, _ in entries)
    distribution = _merge(tuple(sorted(w for _, w in entries)))
    return sum(m for s, m in distribution if s >= total) / comb(2 * n, n) ** len(entries)


def decide(q, a, b, method, *, n):
    # The input is always a complete matched panel from the benchmark. The
    # existing validator also catches aliased or repeated frequency tables.
    baseline = paired_evidence(q, a, b, n=n)
    if baseline["reason"] in ("incomplete", "repeated"):
        return baseline["reason"]
    left, right = (_table(q, x, y, method, n) for x, y in ((b, a), (a, b)))
    toward, reverse = _tail(left, n), _tail(right, n)
    if method == "original":
        assert toward == baseline["toward_claim_p"] and reverse == baseline["toward_other_p"]
    if toward is None or reverse is None:
        return "low_information"
    if min(toward, reverse) > LIMIT:
        return "unclear"
    if max(toward, reverse) <= LIMIT:
        return "both"
    if reverse < toward:
        a, b = b, a
        left = right
        direction = "other"
        reverse = toward
    else:
        direction = "claim"
    # Preserve the original per-prompt JS veto, using the same rounded distances.
    from verityprobe.stats import jensen_shannon_divergence as jsd

    gaps = [
        round(10000 * jsd(q[k].counts, b[k].counts)) - round(10000 * jsd(q[k].counts, a[k].counts))
        for k in STANDARD
    ]
    if sum(gaps) <= max(gaps):
        return "distance"
    if reverse < 0.05:
        return "drift"
    if separation(q, a, b) < MIN_SEPARATION:
        return "weak_separation"
    if not all((v := _tail(left, n, k)) is not None and v <= LIMIT for k in left):
        return "unstable"
    return direction


def compare(q, a, b, n):
    return {method: decide(q, a, b, method, n=n) for method in METHODS}


def run(repeats, seed):
    from benchmarks.pair_id import V2, directions
    from benchmarks.sibling_direction import mix, rows, split

    raw = BUNDLED.read_bytes()
    if repeats < 1 or hashlib.sha256(raw).hexdigest() != V2:
        raise ValueError("expected signed V2 and positive repeats")
    refs = decode_release(raw).profiles
    output = {}
    for i, ref in enumerate(refs):
        (peer,) = [p for p in refs if p.family == ref.family and p is not ref]
        foreign = [p for p in refs if p.family != ref.family]
        base = random.Random(seed + i)
        noise = random.Random(seed + i + 45678)
        result = {m: {} for m in METHODS}
        for j in range(repeats):
            a, q = split(ref, base)
            b, other = split(peer, base)
            _, outside = split(foreign[j % len(foreign)], noise)
            a, b = rows(a), rows(b)
            keys = sorted(STANDARD)
            noise.shuffle(keys)
            clusters = [(k, pos) for k in keys for pos in range(5)]
            shuffled = clusters.copy()
            noise.shuffle(shuffled)
            trials = {"pure": rows(q), "foreign": rows(outside)}
            for n in (9, 23, 45):
                for kind, order in (("random", shuffled), ("cluster", clusters)):
                    trials[f"{kind}_{n}"] = mix(q, other, order, n)
            for key, query in trials.items():
                response = compare(query, a, b, 5)
                original = response["original"]
                assert (original if original in ("claim", "other") else "skip") == directions(
                    query, a, b
                )[1]
                for method, reason in response.items():
                    result[method].setdefault(key, Counter())[reason] += 1
        output[ref.model_id] = result
        _merge.cache_clear()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    print(
        json.dumps(
            {"seed": args.seed, "repeats": args.repeats, "results": run(args.repeats, args.seed)},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
