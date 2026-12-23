"""Offline paired replay of the optional historical control check.

Public answers: Tomáš Bruckner, Zenodo 21278557, CC BY 4.0. Request
labels define test cases only. All substitutions and stale priors are simulated.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.models import ProtocolDNA
from verityprobe.routing import historical_answers, pooled_history_check, routing_test
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .history_weighting import ALERTS, mix, profile
    from .transfer_gap import observed, synthetic
else:
    from history_weighting import ALERTS, mix, profile
    from transfer_gap import observed, synthetic


def compare(batch, direct, history):
    """All settings see the same answers and keep the same denominator."""
    short = compare_single_token_profiles(batch, direct)
    if not short["sufficient_data"]:
        return Counter(trials=1, inconclusive=1)
    basic = routing_test(batch, direct, supplemental=True)
    weighted = routing_test(batch, direct, supplemental=True, history=history) if history else basic
    pool = pooled_history_check(batch, direct, history, weighted)

    def alert(route):
        comparison = {**short, "routing": route}
        return fuse_verification_verdict(comparison, {}, {}, ProtocolDNA())[0] in ALERTS

    before = alert(weighted)
    after = alert({**weighted, "history_pool": pool})
    return Counter(
        trials=1,
        history_available=int(bool(history)),
        drift_veto=int(pool.get("reason") == "history_drift"),
        rarity_veto=int(pool.get("reason") == "control_rarity"),
        pooled_checks=int(pool["available"]),
        default=int(alert(basic)),
        weighted=int(before),
        pooled=int(after),
        gained=int(after and not before),
        lost=int(before and not after),
    )


def altered_history(prior, alternate, stress):
    """Perturb only a synthetic prior, leaving the two live endpoints unchanged."""
    if stress == "constant":
        return {k: [Counter(row).most_common(1)[0][0]] * len(row) for k, row in prior.items()}
    if stress == "cache":
        return {k: [row[i - i % 2] for i in range(len(row))] for k, row in prior.items()}
    if stress == "drift":
        return {
            k: [alternate[k][i] if i % 5 == 0 else value for i, value in enumerate(row)]
            for k, row in prior.items()
        }
    if stress is not None:
        raise ValueError("Unknown prior stress mode")
    return prior


def evaluate(rows, rates, stress=None):
    rates = sorted(set(rates))
    if stress and rates != [0]:
        raise ValueError("Prior stress tests need unmodified live endpoints")
    seen = set()
    totals = defaultdict(Counter)
    for tag, control_id, name, family, h, r, t, a in rows:
        direct = profile(name, family, r, "direct")
        prior = profile(name, family, altered_history(h, a, stress), "history")
        history = historical_answers(direct, [prior])
        for rate in rates:
            if rate == 0:
                if control_id in seen:
                    continue
                seen.add(control_id)
            batch = mix(t, a, tag, rate)
            totals[rate].update(compare(batch, direct.single_token, history))
    if not totals:
        raise ValueError("No matched trials")
    fields = (
        "trials",
        "inconclusive",
        "history_available",
        "drift_veto",
        "rarity_veto",
        "pooled_checks",
        "default",
        "weighted",
        "pooled",
        "gained",
        "lost",
    )
    return [
        dict(rate=rate, **{k: counts[k] for k in fields}) for rate, counts in sorted(totals.items())
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument(
        "--cohort", choices=("original", "cross", "other", "external"), default="original"
    )
    parser.add_argument("--seed", type=int, default=773041)
    parser.add_argument("--seeds", type=int, default=250)
    parser.add_argument("--stress", choices=("constant", "drift", "cache"))
    parser.add_argument("--rates", type=int, choices=(0, 5, 10, 25, 100), nargs="+")
    args = parser.parse_args()
    if args.stress and (args.dataset or args.rates):
        parser.error("Stress tests use simulated controls only. Omit --dataset and --rates.")
    if args.dataset:
        rows = observed(args.dataset, args.languages.split("-"), args.cohort, args.seed)
    elif args.cohort in ("original", "cross") and args.seeds > 0:
        rows = synthetic(args.cohort, args.seed, args.seeds)
    else:
        parser.error("Simulation requires original/cross and a positive seed count")
    rates = [0] if args.stress else args.rates or [0, 5, 10, 25]
    print(json.dumps(evaluate(rows, rates, args.stress), indent=2))
