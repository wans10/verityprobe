"""Synthetic research only. Train on disjoint mock controls before opening test draws."""

from __future__ import annotations

import json
from collections import Counter
from math import comb

from benchmarks.relay_lab import SHORT, Script, plan
from verityprobe.sibling import STANDARD


def batch(source, seed):
    script = Script(source, seed)
    return {
        key: Counter(script.draw(prompt)[0] for _ in range(10)) for prompt, key in SHORT.items()
    }


def learn(first, second):
    """Fix favorable symbols in two disjoint calibration blocks. No query enters selection."""
    selected = {}
    for key in sorted(STANDARD):
        blocks = []
        for a, b in (first, second):
            if len(a) != len(b) or len(a) != 2:
                raise ValueError("Two calibration draws per model required")
            left = a[0][key] + a[1][key]
            right = b[0][key] + b[1][key]
            blocks.append({w for w, n in right.items() if n - left[w] >= 4})
        shared = blocks[0] & blocks[1]
        if shared:
            selected[key] = shared
    return selected


def tail(items):
    """Conditional upper tail for the preselected tokens, keeping prompt totals fixed."""
    dist = [1]
    observed = 0
    for a, b in items:
        pool = a + b
        observed += a
        nxt = [0] * (len(dist) + 10)
        for take in range(max(0, pool - 10), min(pool, 10) + 1):
            mass = comb(pool, take) * comb(20 - pool, 10 - take)
            for k, ways in enumerate(dist):
                nxt[k + take] += mass * ways
        dist = nxt
    return sum(dist[observed:]) / sum(dist)


def supports(query, anchor, selected):
    if query.keys() != STANDARD or anchor.keys() != STANDARD or len(selected) < 3:
        return False
    for rows in (query, anchor):
        if any(
            sum(row.values()) != 10 or any(type(n) is not int or n <= 0 for n in row.values())
            for row in rows.values()
        ):
            return False
    items = [
        tuple(sum(rows[k].get(w, 0) for w in vocab) for rows in (query, anchor))
        for k, vocab in sorted(selected.items())
    ]
    return (
        sum(a > b for a, b in items) >= 3
        and tail(items) <= 0.01 / 3
        and all(tail(items[:i] + items[i + 1 :]) <= 0.05 for i in range(len(items)))
    )


def evaluate(rounds=40):
    for case in plan():
        if case.kind not in ("tier", "version"):
            continue

        def calibration(source, start):
            return [batch(source, start), batch(source, start + 1)]

        selected = learn(
            *[
                (calibration(case.claim, start), calibration(case.upstream, start + 10))
                for start in (40000, 40002)
            ]
        )
        totals = Counter()
        for n in range(rounds):
            anchor = batch(case.claim, 41000 + n)
            same = batch(case.claim, 42000 + n)
            other = batch(case.upstream, 43000 + n)
            totals["same"] += supports(same, anchor, selected)
            totals["changed"] += supports(other, anchor, selected)
            # Changing two rows of an otherwise normal query must be tracked separately.
            altered = same.copy()
            for key in list(selected)[:2]:
                altered[key] = other[key]
            totals["two_prompts"] += supports(altered, anchor, selected)
        yield dict(
            claim=case.claim,
            paired=case.upstream,
            questions=len(selected),
            per_arm=rounds,
            retest_leads=dict(totals),
        )


if __name__ == "__main__":
    print(json.dumps(list(evaluate()), indent=2))
