"""Test only the signed pair's short-answer vetoes on disjoint five-draw splits of V2."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter

from benchmarks.sibling_direction import mix, rows, split
from verityprobe.library import BUNDLED, decode_release
from verityprobe.pair_id import MIN_SEPARATION, separation, stable_direction
from verityprobe.sibling import STANDARD, paired_evidence

V2 = "f06553a8f59959ce3476153238b2650050510990f1a183d7e8ceb26965872bec"
POSITIONS = (0, 9, 23, 45)
SEEDS = (25122026, 381716, 981237, 20261225, 140973, 680431)


def directions(q, a, b):
    result = paired_evidence(q, a, b, n=5)
    reason = result["reason"]
    if reason not in {"claim", "other"}:
        return "skip", "skip"
    near, far, p = (
        (a, b, result["toward_other_p"]) if reason == "claim" else (b, a, result["toward_claim_p"])
    )
    stable = (
        p >= 0.05
        and separation(q, near, far) >= MIN_SEPARATION
        and stable_direction(q, near, far, n=5)
    )
    return reason, reason if stable else "skip"


def experiment(refs, a, repeats, seed):
    (b,) = [r for r in refs if r.family == a.family and r is not a]
    if a.sampling_settings != b.sampling_settings:
        raise ValueError("Incompatible sibling settings")
    foreign = [p for p in refs if p.family != a.family]
    rng = random.Random(seed)
    controls = random.Random(seed + 10**6)
    results = {str(k): [Counter(), Counter()] for k in (*POSITIONS, "outside")}
    for i in range(repeats):
        left, q = split(a, rng)
        right, other = split(b, rng)
        x, y = rows(left), rows(right)
        order = [(k, j) for k in sorted(STANDARD) for j in range(5)]
        rng.shuffle(order)
        for n in POSITIONS:
            outcome = directions(mix(q, other, order, n), x, y)
            for counter, answer in zip(results[str(n)], outcome, strict=True):
                counter[answer] += 1
        _, negative = split(foreign[i % len(foreign)], controls)
        for counter, answer in zip(
            results["outside"], directions(rows(negative), x, y), strict=True
        ):
            counter[answer] += 1
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, action="append")
    args = parser.parse_args()
    raw = BUNDLED.read_bytes()
    if args.repeats < 1 or hashlib.sha256(raw).hexdigest() != V2:
        parser.error("Requires positive repeats and signed library V2")
    refs = decode_release(raw).profiles
    for seed in args.seed or SEEDS:
        print(
            json.dumps(
                {
                    "seed": seed,
                    "repeats": args.repeats,
                    "columns": ["direction", "guarded_direction"],
                    "results": {
                        p.model_id: experiment(refs, p, args.repeats, seed)
                        for p in refs
                        if p.family in ("google", "anthropic")
                    },
                },
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
