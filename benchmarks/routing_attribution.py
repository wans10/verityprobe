"""Offline stress tests for two assumptions that fail on unknown relays.

An exploratory family direction may be wrong if a reference is missing. The
fraction experiment goes further and supplies the true second label in advance.
Neither result participates in online verification.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.routing import family_counts, routing_test

if __package__:
    from .mixed_routing import PAIRS, sample_trials
    from .panel_selection import UNSEEN, UNSEEN_PAIRS
    from .public_fingerprints import FAMILIES, load_samples
else:
    from mixed_routing import PAIRS, sample_trials
    from panel_selection import UNSEEN, UNSEEN_PAIRS
    from public_fingerprints import FAMILIES, load_samples


def two_source_interval(batch, primary, alternative, seed):
    """Invert a two-sided Hoeffding bound for a *prespecified* pair.

    Use half of each reference to select answers more likely under B. Score
    only fresh observations of A, B and T. For a common Bernoulli route
    probability f, E[T - (1-f)A - fB] = 0 per prompt. The sum of squared
    ranges for the reference terms is bounded above by max(1/nA, 1/nB).
    Requires independent draws, stable settings and no selective missingness.
    """
    rng = random.Random(seed)

    def split(counts):
        values = sorted(Counter(counts).elements())
        rng.shuffle(values)
        n = len(values) // 2
        return Counter(values[:n]), Counter(values[n:])

    signal = gap = variance_bound = 0.0
    prompts = 0
    for key in sorted(batch.keys() & primary.keys() & alternative.keys()):
        a, a2 = split(primary[key].counts)
        b, b2 = split(alternative[key].counts)
        t = batch[key].counts
        nt = sum(t.values())
        if min(a.total(), b.total(), nt) < 3:
            continue
        selected = {k for k in b if b[k] * a.total() > a[k] * b.total()}
        if not selected:
            continue

        def score(counts, keys=selected):
            return sum(counts.get(k, 0) for k in keys) / sum(counts.values())

        signal += score(t) - score(a2)
        gap += score(b2) - score(a2)
        variance_bound += 1 / nt + 1 / min(a2.total(), b2.total())
        prompts += 1
    radius = math.sqrt(0.5 * math.log(40) * variance_bound)
    if prompts < 6 or gap <= radius:
        return None
    lo, hi = max(0.0, (signal - radius) / gap), min(1.0, (signal + radius) / gap)
    if lo > hi:
        return None
    return {"estimate": min(1.0, max(0.0, signal / gap)), "low": lo, "high": hi}


def evaluate(path, languages, seed, cohort="original"):
    # Include the old library as distractors in the disjoint-label cohort.
    families = FAMILIES if cohort != "holdout" else {**FAMILIES, **UNSEEN}
    pairs = {
        "original": PAIRS,
        "holdout": UNSEEN_PAIRS,
        "cross": (("qwen", "glm"), ("doubao", "kimi")),
    }[cohort]
    refs, targets, _ = load_samples(path, languages, families=families)
    known = {p.model_id: p for p in refs}
    banks = {}
    results = defaultdict(Counter)
    for ref, b, rate, _n, base, batch in sample_trials(
        refs, targets, seed, (0, 5, 10, 25, 50, 100), random_routes=True, pairs=pairs
    ):
        if ref.model_id not in banks:
            banks[ref.model_id] = family_counts(ref, refs)
        bank = banks[ref.model_id]
        counts = results[rate]
        counts["cases"] += 1
        for key, groups in (
            ("all", bank),
            ("withheld", {fam: rows for fam, rows in bank.items() if fam != b.family}),
        ):
            result = routing_test(batch, base, groups, exploratory=True)
            counts[key + "_proposed"] += int("family_evidence" in result)
            label = result.get("family_direction")
            counts[key + "_called"] += int(bool(label))
            counts[key + "_wrong"] += int(bool(label) and (rate == 0 or label != b.family))

        # Oracle diagnostic only. Never feed b.model_id or this result into detection.
        interval = two_source_interval(batch, base, known[b.model_id].single_token, seed)
        if interval:
            counts["oracle_intervals"] += 1
            counts["oracle_covered"] += int(interval["low"] <= rate / 100 <= interval["high"])
            counts["oracle_width_sum"] += interval["high"] - interval["low"]
            counts["oracle_error_sum"] += abs(interval["estimate"] - rate / 100)
    return dict(languages=languages, seed=seed, cohort=cohort, random_routes=True, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="ar-ru")
    parser.add_argument("--seed", type=int, default=722901)
    parser.add_argument("--cohort", choices=("original", "holdout", "cross"), default="original")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, args.languages, args.seed, args.cohort), indent=2))
