"""Stress the numerical retest suggestion. All observations are synthetic."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from random import Random

from benchmarks.direct_substitution import _draw
from verityprobe.cross_provider import V3
from verityprobe.library import decode_release
from verityprobe.retest_contrast import comparisons, review_index, stable_lead
from verityprobe.sibling import STANDARD
from verityprobe.stats import jensen_shannon_divergence


def simulate(rounds: int, seed: int) -> dict:
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Use positive rounds")
    rng = Random(seed)
    groups = defaultdict(list)
    for p in sorted(decode_release(V3.read_bytes()).profiles, key=lambda p: p.model_id):
        groups[p.family].append(p.single_token)
    if len(groups) != 3 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Expected a full V3 panel")
    counts = defaultdict(Counter)

    def record(kind, panel, claim, truth, rows, tables):
        lead = review_index(panel, claim)
        status = (
            "no_hint"
            if lead is None
            else "claim_closest"
            if lead == claim
            else "correct_peer"
            if lead == truth
            else "wrong_peer"
        )
        if lead is not None and stable_lead(rows, tables, lead) is None:
            counts[kind]["blocked_" + status] += 1
        else:
            counts[kind][status] += 1
        counts[kind]["total"] += 1

    for _ in range(rounds):
        for group in groups.values():
            refs = [_draw(row, rng, 1) for row in group]
            for i, source in enumerate(group):
                query = _draw(source, rng, 1)
                panel = comparisons(query, refs)
                record("same", panel, i, i, query, refs)
                for j in range(4):
                    if j != i:
                        record("substitution", panel, j, i, query, refs)
                concentrated = _draw(source, rng, 2)
                record("concentrated", comparisons(concentrated, refs), i, i, concentrated, refs)
                peer = (i + 1) % 4
                changed = _draw(group[peer], rng, 1)
                # Deliberately use the two most dissimilar questions for the
                # local-shift control. Never count these as whole substitutions.
                keys = sorted(
                    sorted(STANDARD),
                    key=lambda k: jensen_shannon_divergence(query[k].counts, changed[k].counts),
                    reverse=True,
                )
                for n in (1, 2):
                    partial = {**query, **{k: changed[k] for k in keys[:n]}}
                    record(f"changed_{n}", comparisons(partial, refs), i, i, partial, refs)
                # A missing real reference must not be replaced with a guessed ID.
                reduced = panel[:i] + panel[i + 1 :]
                record("missing", reduced, 0, None, query, refs[:i] + refs[i + 1 :])
    return dict(synthetic=True, requests=0, rounds=rounds, seed=seed, totals=dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=58783)
    args = parser.parse_args()
    print(json.dumps(simulate(args.rounds, args.seed), sort_keys=True, indent=2))
