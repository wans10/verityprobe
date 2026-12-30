"""Paired false calls, retained IDs and controls for uneven missing replies.

Public samples are OpenRouter request labels, Tomáš Bruckner, Zenodo 21278557,
CC BY 4.0. No API requests or fingerprint registry writes.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from verityprobe.models import SingleTokenDistribution
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.stats import assess_identification, rank_candidate_models

if __package__:
    from .answer_loss import drop_answers
    from .five_family_blind import FIVE, masked
    from .public_fingerprints import EXTRA_FAMILIES, load_samples
    from .sibling_checks import synthetic_profile
else:
    from answer_loss import drop_answers
    from five_family_blind import FIVE, masked
    from public_fingerprints import EXTRA_FAMILIES, load_samples
    from sibling_checks import synthetic_profile


MIN_RATE_GAP = 0.05
RATE_LIMIT = 0.001
CONCENTRATION_LIMIT = 0.05


def _rate_tail(rows: list[tuple[int, int, int, int]]) -> float:
    """Exact doubled smaller tail of total missed target replies.

    Each row is (target attempts, reference attempts, target missing, reference missing).
    Condition on the total missed on each prompt and allocate those labels uniformly.
    Integer coefficients count allocations, including ties, without expanding samples.
    """
    weights = [1]
    observed = 0
    for n, m, x, y in rows:
        k = x + y
        low, high = max(0, k - m), min(k, n)
        if low == high:
            continue
        observed += x - low
        ways = [math.comb(n, i) * math.comb(m, k - i) for i in range(low, high + 1)]
        updated = [0] * (len(weights) + len(ways) - 1)
        for i, a in enumerate(weights):
            for j, b in enumerate(ways):
                updated[i + j] += a * b
        weights = updated
    tail = min(sum(weights[: observed + 1]), sum(weights[observed:]))
    return min(1.0, 2 * tail / sum(weights))


@lru_cache(maxsize=512)
def _occupancy_tail(sizes: tuple[int, ...], missing: int, touched: int) -> float:
    """Probability that uniform losses hit at most this many prompts.

    Count subsets of prompts by total capacity. A loss allocation touching
    exactly i prompts appears in C(P-i, j-i) supersets of size j. Subtract
    these copies in increasing order to recover the exact occupancy counts.
    """
    if touched >= min(len(sizes), missing):
        return 1.0
    subsets = [Counter({0: 1})] + [Counter() for _ in range(touched)]
    for i, n in enumerate(sizes):
        for j in range(min(i + 1, touched), 0, -1):
            for capacity, count in subsets[j - 1].items():
                subsets[j][capacity + n] += count
    exact = []
    for j, capacities in enumerate(subsets):
        total = sum(count * math.comb(n, missing) for n, count in capacities.items())
        copies = sum(v * math.comb(len(sizes) - i, j - i) for i, v in enumerate(exact))
        exact.append(total - copies)
    return sum(exact) / math.comb(sum(sizes), missing)


def availability_evidence(
    target: dict[str, SingleTokenDistribution],
    reference: dict[str, SingleTokenDistribution],
) -> dict | None:
    """Include wholly missing prompts. Treat unequal depths as unequal capacities."""
    rows = []
    for key in sorted(target.keys() & reference.keys()):
        left, right = target[key], reference[key]
        a, b = sum(left.counts.values()), sum(right.counts.values())
        n, m = (
            max(left.total_trials, a + left.error_count),
            max(right.total_trials, b + right.error_count),
        )
        if not n or not m:
            continue
        rows.append((n, m, n - a, m - b))
    # Bound exact enumeration for custom panels far beyond the supported depths.
    if not 6 <= len(rows) <= 64 or sum(n + m for n, m, _, _ in rows) > 1024:
        return None
    delta = math.fsum((x * m - y * n) / (n + m) for n, m, x, y in rows)
    if not delta:
        return None
    lower = 0 if delta > 0 else 1
    sizes = tuple(sorted(row[lower] for row in rows))
    missing = sum(row[lower + 2] for row in rows)
    touched = sum(row[lower + 2] > 0 for row in rows)
    worse = sum((x * m - y * n) * (1 if lower == 0 else -1) > 0 for n, m, x, y in rows)
    return dict(
        side="target" if lower == 0 else "reference",
        attempts=sum(sizes),
        missing=missing,
        prompts=len(rows),
        affected=touched,
        disadvantaged=worse,
        rate_p=_rate_tail(rows),
        concentration_p=_occupancy_tail(sizes, missing, touched),
    )


def would_withhold(target, ref, match):
    if match.valid_rate_gap is None or match.valid_rate_gap < MIN_RATE_GAP:
        return False
    evidence = availability_evidence(target.single_token, ref.single_token)
    return bool(
        evidence
        and evidence["disadvantaged"] >= 3
        and evidence["rate_p"] <= RATE_LIMIT
        and evidence["concentration_p"] <= CONCENTRATION_LIMIT
    )


def paired(target, ranking, references, recheck=False):
    """Counterfactual demotion of an existing ID only. Never rerank or change the family."""
    before = assess_identification(ranking, recheck_siblings=recheck)
    after = before
    if before.model_id is not None:
        match = next(m for m in ranking if m.model_id == before.model_id)
        if would_withhold(target, references[before.model_id], match):
            after = before.model_copy(update={"model_id": None, "level": "family"})
    counts = Counter(
        queries=1,
        family_correct=int(after.family == target.family),
        family_wrong=int(after.family not in (target.family, "unknown")),
    )
    for side, decision in (("before", before), ("after", after)):
        counts[side + "_correct"] = int(decision.model_id == target.model_id)
        counts[side + "_wrong"] = int(decision.model_id not in (target.model_id, None))
        counts[side + "_abstained"] = int(decision.model_id is None)
    return counts


def public(dataset, languages, seed, group, *, full_panel=False, recheck=False):
    refs, queries, _ = load_samples(
        dataset,
        languages,
        split_seed=seed,
        standard_seed=None if full_panel else seed,
        families=EXTRA_FAMILIES if group == "extra" else None,
    )
    if group == "five":
        refs = [r for r in refs if r.family in FIVE]
    labels = {r.model_id: r for r in refs}
    totals = defaultdict(Counter)
    # Rank once per target. For these unique, nonconflicting labels, subsets
    # have the same scores and ordering. Ignore legacy relative ranking weights.
    panels = {}
    if group == "five":
        choices = {}
        for family in FIVE:
            names = sorted(p.model_id for p in refs if p.family == family)
            choices[family] = random.Random(f"{seed}:{family}").sample(names, 3)
        for size in (1, 2, 3):
            panels[f"per_family_{size}"] = {k for names in choices.values() for k in names[:size]}
    for target in queries:
        _, rank = rank_candidate_models(masked(target), refs)
        if target.model_id not in labels:
            totals["outside"].update(paired(target, rank, labels, recheck))
            continue
        for name, ids in panels.items():
            totals[name].update(
                paired(target, [m for m in rank if m.model_id in ids], labels, recheck)
            )
        totals["present"].update(paired(target, rank, labels, recheck))
        totals["no_id"].update(
            paired(target, [m for m in rank if m.model_id != target.model_id], labels, recheck)
        )
        totals["no_family"].update(
            paired(target, [m for m in rank if m.family != target.family], labels, recheck)
        )
    return dict(totals)


def loss_controls(depth, repeats, *, recheck=False):
    """Same persona for target and true reference. Drop only target replies."""
    if repeats < 1:
        raise ValueError("Expected a positive number of repetitions")
    totals = defaultdict(Counter)
    names = list(MOCK_PERSONAS)
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        for j in range(repeats):
            tag = f"availability:{depth}:{name}:{j}"
            ref = synthetic_profile(name, depth, tag + "-ref")
            sibling = synthetic_profile(name, depth, tag + "-sibling", other, 0.60)
            rival = synthetic_profile(other, depth, tag + "-outside")
            target = synthetic_profile(name, depth, tag + "-target")
            target.model_id = ref.model_id
            for percent in (0, 5, 10, 20):
                query = drop_answers(target, tag, percent / 100)
                _, rank = rank_candidate_models(
                    masked(query).model_copy(update={"source": "demo", "provider": "mock"}),
                    [ref, sibling, rival],
                )
                totals[percent].update(
                    paired(query, rank, {r.model_id: r for r in (ref, sibling, rival)}, recheck)
                )
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--languages", choices=("en-zh", "ar-ru", "zh-ru", "en-ar"), default="en-zh"
    )
    parser.add_argument("--group", choices=("five", "seven", "extra"), default="five")
    parser.add_argument("--seed", type=int, default=638821)
    parser.add_argument("--full-panel", action="store_true")
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--depth", choices=("standard", "deep"), default="standard")
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.dataset:
        data = public(
            args.dataset,
            args.languages,
            args.seed,
            args.group,
            full_panel=args.full_panel,
            recheck=args.recheck,
        )
    else:
        data = loss_controls(args.depth, args.repeats, recheck=args.recheck)
    print(json.dumps(data, indent=2, sort_keys=True))
