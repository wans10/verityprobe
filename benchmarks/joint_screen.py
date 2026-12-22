"""Paired short-answer replay of the joint permutation screen, without API calls.

Public source: Tomáš Bruckner, Zenodo 21278557, CC BY 4.0.
All substitutions are simulated. Real deployments are unverified.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.models import ProtocolDNA
from verityprobe.routing import family_counts, historical_answers, routing_test
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .history_weighting import ALERTS, PUBLIC_PAIRS, mix, profile, public_panel
    from .transfer_gap import _external_blocks, label_pairs
else:
    from history_weighting import ALERTS, PUBLIC_PAIRS, mix, profile, public_panel
    from transfer_gap import _external_blocks, label_pairs


def paired(target, direct, groups, history):
    """Keep the original p-values, inputs and quality gates identical for both decisions."""
    short = compare_single_token_profiles(target, direct)
    if not short["sufficient_data"]:
        return Counter(trials=1, inconclusive=1)
    route = routing_test(target, direct, groups, supplemental=True, history=history or None)
    previous = route.copy()
    if "supplement" in route:
        previous["supplement"] = route["supplement"].copy()
        previous["supplement"].pop("joint")

    def alert(direction):
        verdict = fuse_verification_verdict({**short, "routing": direction}, {}, {}, ProtocolDNA())[
            0
        ]
        return verdict in ALERTS

    old, new = alert(previous), alert(route)
    return Counter(
        trials=1,
        before=int(old),
        after=int(new),
        gained=int(new and not old),
        lost=int(old and not new),
        eligible=int("joint" in route.get("supplement", {})),
    )


def controls(dataset, languages, seed, splits, *, library=False, history=False):
    """Shuffle only the repetition slots, retaining missing attempts and original IDs.

    Within a split the three batches are disjoint. Successive splits reuse
    source answers, so totals are not independent trials or live error rates.
    """
    if splits < 1:
        raise ValueError("Need at least one split")
    labels, keys, take = public_panel(dataset, languages, seed)
    raw = {m: [take(m, offset) for offset in (0, 10, 20)] for m in labels}
    total = Counter()
    for idx in range(splits):
        profiles = {}
        for name in sorted(labels):
            batches = [{}, {}, {}]
            for k in keys:
                slots = [x for block in raw[name] for x in block[k]]
                random.Random(f"joint:{seed}:{idx}:{name}:{k}").shuffle(slots)
                for j, batch in enumerate(batches):
                    batch[k] = slots[10 * j : 10 * (j + 1)]
            profiles[name] = [
                profile(name, labels[name], batch, part)
                for batch, part in zip(batches, ("prior", "direct", "relay"), strict=True)
            ]
        archive = [p[0] for p in profiles.values()]
        for _, direct, relay in profiles.values():
            groups = family_counts(direct, archive) if library else {}
            prior = historical_answers(direct, archive) if history else {}
            total.update(paired(relay.single_token, direct.single_token, groups, prior))
    return dict(rate=0, splits=splits, models=len(labels), **total)


def evaluate(dataset, languages, seed, rates, *, external=False, library=False, history=False):
    labels, keys, take = public_panel(dataset, languages, seed)
    extra = _external_blocks(dataset, languages, keys) if external else None
    cohorts = ("external",) if external else PUBLIC_PAIRS
    archive = [profile(m, labels[m], take(m, 0), "prior") for m in sorted(labels)]
    references = {}
    totals = defaultdict(Counter)
    rates = sorted(set(rates))
    for cohort in cohorts:
        for name, other in label_pairs(labels, cohort, seed, extra):
            # Exclude zero-routing duplicates, but keep every positive-rate pair.
            first = name not in references
            if first:
                ref = profile(name, labels[name], take(name, 10), "direct")
                references[name] = (
                    ref.single_token,
                    family_counts(ref, archive) if library else {},
                    historical_answers(ref, archive) if history else {},
                )
            genuine = take(name, 20)
            alternate = extra[other] if external else take(other, 20)
            for rate in rates:
                if rate == 0 and not first:
                    continue
                target = mix(genuine, alternate, f"{seed}:{name}:{other}", rate)
                totals[rate].update(paired(target, *references[name]))
    if not totals:
        raise ValueError("No matched trials")
    fields = ("trials", "inconclusive", "eligible", "before", "after", "gained", "lost")
    return [dict(rate=k, **{field: totals[k][field] for field in fields}) for k in rates]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--languages", choices=("en-zh", "ar-ru", "en-ar", "zh-ru"), default="en-zh"
    )
    parser.add_argument("--seed", type=int, default=526400)
    parser.add_argument("--rates", type=int, nargs="+", choices=(0, 5, 10, 25, 100))
    parser.add_argument(
        "--external", action="store_true", help="Use six held-out substitute groups"
    )
    parser.add_argument(
        "--library", action="store_true", help="Include frozen alternative family samples"
    )
    parser.add_argument(
        "--history", action="store_true", help="Use an independent same-ID sample when available"
    )
    parser.add_argument("--null-splits", type=int, help="Repeated same-label controls only")
    args = parser.parse_args()
    inputs = (args.dataset, args.languages.split("-"), args.seed)
    options = dict(history=args.history, library=args.library)
    if args.null_splits is not None:
        if args.null_splits < 1 or args.external or args.rates:
            parser.error("--null-splits requires a positive count without --external or --rates")
        result = [controls(*inputs, args.null_splits, **options)]
    else:
        result = evaluate(*inputs, args.rates or (0, 5, 10, 25), external=args.external, **options)
    print(json.dumps(result, indent=2))
