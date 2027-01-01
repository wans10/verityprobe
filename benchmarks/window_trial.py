"""Reproducible, no-network checks of single-pass retest gates. No file writes."""

from __future__ import annotations

import asyncio
import json
import random
from collections import Counter
from itertools import combinations

from benchmarks.relay_lab import plan, trial
from verityprobe.cross_provider import V3
from verityprobe.library import decode_release
from verityprobe.sibling import STANDARD
from verityprobe.single_pass import _outside


def controls(refs, *, draws=40):
    """Stress one necessary condition. A positive is not a full-engine decision."""
    rng = random.Random(883)
    total = Counter()
    hits = Counter()

    def draw(p):
        counts = p.counts
        return Counter(rng.choices(list(counts), weights=list(counts.values()), k=5))

    keys = sorted(STANDARD)

    def windows(record):
        return [{k: draw(record.single_token[k]) for k in keys} for _ in range(2)]

    def probe(label, a, b, ref):
        total[label] += 1
        # The algorithm requires a difference from *every* reference.
        # A rejection against the source alone rules out any new lead.
        hits[label] += int(_outside(a, b, [ref]))

    for ref in refs:
        for _ in range(draws):
            a, b = windows(ref)
            probe("bootstrap", a, b, ref)
        base = windows(ref)
        for i, j in combinations(keys, 2):
            a, b = [half.copy() for half in base]
            for k in (i, j):
                # Complete non-overlap in just two rows, preserving all others.
                a[k] = Counter({"outside_a": 3, "outside_b": 2})
                b[k] = Counter({"outside_a": 2, "outside_b": 3})
            probe("two_changed", a, b, ref)
    return {"tested": dict(total), "passed_necessary_gate": dict(hits)}


async def run():
    refs = decode_release(V3.read_bytes()).profiles
    result = controls(refs)
    print(json.dumps(result), flush=True)
    for seed in (1181, 2129):
        for case in plan():
            if case.kind == "translated":
                print(json.dumps(await trial(case, seed=seed)), flush=True)


if __name__ == "__main__":
    asyncio.run(run())
