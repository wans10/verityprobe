"""Paired offline replay of scheduled bursts and shuffled controls.

Public answers: Tomáš Bruckner, Zenodo 21278557, CC BY 4.0. OpenRouter
request labels only. All routing positions and scan orders are synthetic.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.bursts import burst_test
from verityprobe.models import ProtocolDNA
from verityprobe.routing import routing_test, within_scan_drift
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .history_weighting import ALERTS
    from .panel_simulation import wrap
    from .transfer_gap import observed, synthetic
else:
    from history_weighting import ALERTS
    from panel_simulation import wrap
    from transfer_gap import observed, synthetic


def shuffled(series, tag):
    """Change order only. Preserve the exact missing slots for every prompt."""
    result = {}
    for key, observations in series.items():
        valid = list(filter(None, observations))
        random.Random(f"{tag}:{key}").shuffle(valid)
        result[key] = [valid.pop() if answer else "" for answer in observations]
    return result


def inject(primary, other, tag, rate):
    """Substitute a single contiguous run in round-major order, counting failures."""
    m = len(primary)
    slots = m * len(next(iter(primary.values())))
    count = round(slots * rate / 100)
    start = random.Random(f"{tag}:run:{rate}").randrange(slots - count + 1)
    return {
        key: [
            other[key][j] if start <= j * m + i < start + count else answer
            for j, answer in enumerate(values)
        ]
        for i, (key, values) in enumerate(primary.items())
    }


def compare(target, direct):
    a, b = ({k: wrap(k, v) for k, v in side.items()} for side in (target, direct))
    short = compare_single_token_profiles(a, b)
    burst = {}
    if short["sufficient_data"]:
        short["routing"] = routing_test(a, b, supplemental=True)
        short["within_scan"] = within_scan_drift(target)
        short["reference_window"] = within_scan_drift(direct)
        burst = burst_test(target, direct)
    before = fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0]
    after = fuse_verification_verdict({**short, "burst": burst}, {}, {}, ProtocolDNA())[0]
    return Counter(
        trials=1,
        available=int(burst.get("available", False)),
        target_flags=int(burst.get("target", {}).get("suspect", False)),
        reference_flags=int(burst.get("reference", {}).get("suspect", False)),
        before=int(before in ALERTS),
        after=int(after in ALERTS),
        gained=int(before not in ALERTS and after in ALERTS),
        lost=int(before in ALERTS and after not in ALERTS),
        before_inconclusive=int(before == "INCONCLUSIVE"),
        after_inconclusive=int(after == "INCONCLUSIVE"),
    )


def evaluate(rows, rates):
    totals = defaultdict(Counter)
    seen = set()
    rates = sorted(set(rates))
    for tag, control_id, _, _, _, direct, genuine, other in rows:
        # Never use the original file order as evidence of a real time trend.
        a = shuffled(genuine, f"{control_id}:relay")
        b = shuffled(other, f"{tag}:other")
        r = shuffled(direct, f"{control_id}:direct")
        for rate in rates:
            if rate == 0:
                if control_id not in seen:
                    totals[rate, "control"].update(compare(a, r))
                    seen.add(control_id)
                continue
            t = inject(a, b, tag, rate)
            totals[rate, "burst"].update(compare(t, r))
            totals[rate, "shuffled"].update(compare(shuffled(t, f"{tag}:shuffle:{rate}"), r))
    if not totals:
        raise ValueError("No trials")
    return [dict(rate=rate, order=order, **row) for (rate, order), row in sorted(totals.items())]


def stress(rows, cached):
    """Isolate the burst check under independent draws or simulated repetition."""
    totals = Counter()
    for tag, _, _, _, _, r, t, _ in rows:
        if cached:
            t = {k: v.copy() for k, v in t.items()}
            for k, values in t.items():
                rng = random.Random(f"{tag}:{k}:cache")
                for j in range(1, len(values)):
                    if rng.random() < 0.5:
                        values[j] = values[j - 1]
        test = burst_test(t, r)
        totals.update(
            trials=1,
            available=int(test["available"]),
            target_flags=int(test.get("target", {}).get("suspect", False)),
            reference_flags=int(test.get("reference", {}).get("suspect", False)),
        )
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument(
        "--cohort", choices=("original", "cross", "other", "external"), default="original"
    )
    parser.add_argument("--seed", type=int, default=311081)
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--stress", choices=("independent", "cache"))
    parser.add_argument("--rates", type=int, choices=(0, 5, 10, 25), nargs="+")
    args = parser.parse_args()
    if args.stress and (args.dataset or args.rates):
        parser.error("Stress mode only checks unmodified simulated endpoints or cached controls")
    if args.dataset:
        rows = observed(args.dataset, args.languages.split("-"), args.cohort, args.seed)
    elif args.cohort in ("original", "cross") and args.seeds > 0:
        rows = synthetic(args.cohort, args.seed, args.seeds)
    else:
        parser.error("Simulation requires original/cross and a positive seed count")
    if args.stress:
        result = stress(rows, args.stress == "cache")
    else:
        result = evaluate(rows, args.rates or [0, 5, 10, 25])
    print(json.dumps(result, indent=2))
