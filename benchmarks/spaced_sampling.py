"""Replay equal-budget schedules on public or synthetic short answers.

Public source: Bruckner, Zenodo 21278557, CC BY 4.0. Time slots and routing
are simulated. Neither request timing nor model weights are authenticated.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.models import ProtocolDNA
from verityprobe.routing import routing_test, within_scan_drift
from verityprobe.schedule import reference_guard, window_quality
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .history_weighting import ALERTS
    from .panel_simulation import wrap
    from .transfer_gap import observed, synthetic
else:
    from history_weighting import ALERTS
    from panel_simulation import wrap
    from transfer_gap import observed, synthetic


def verdicts(target, reference):
    a, b = ({k: wrap(k, v) for k, v in side.items()} for side in (target, reference))
    short = compare_single_token_profiles(a, b)
    if short["sufficient_data"]:
        short["routing"] = routing_test(a, b, supplemental=True)
        short["within_scan"] = within_scan_drift(target)
        short["reference_window"] = within_scan_drift(reference)

    def decide():
        return fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0]

    single = decide()
    if "reference_window" in short:
        short["reference_window"] = reference_guard(short["reference_window"])
    windows = window_quality(target, reference)
    short["split"] = {
        "delay_seconds": 60,
        "windows": windows,
        "sufficient_data": len(windows) == 2 and all(w["sufficient_data"] for w in windows),
    }
    return single, decide()


def route(base, alternate, tag, rate, active):
    """Use the same per-slot draw for every compared activity pattern."""
    if base.keys() != alternate.keys() or {
        len(v) for a in (base, alternate) for v in a.values()
    } != {10}:
        raise ValueError("Expected two five-round windows on identical prompts")
    out = {}
    for key, answers in base.items():
        rng = random.Random(f"spaced:{tag}:{key}")
        out[key] = [
            alternate[key][j] if rng.random() < rate / 100 and active[j // 5] else value
            for j, value in enumerate(answers)
        ]
    return out


def outcome(verdict):
    return Counter(
        trials=1, alerts=int(verdict in ALERTS), inconclusive=int(verdict == "INCONCLUSIVE")
    )


def expected(states, rate, hot):
    """Integrate over a stationary two-state process, not over additional calls."""
    if not 0 <= rate <= hot <= 100 or not hot:
        raise ValueError("Expected overall rate <= active rate")
    if {s["trials"] for s in states.values()} != {states["off"]["trials"]} or states["off"][
        "trials"
    ] < 1:
        raise ValueError("Require equal, positive denominators for all states")
    p = rate / hot
    result = {}
    for metric in ("alerts", "inconclusive"):
        single = (1 - p) * states["off"][metric] + p * states["on"][metric]
        same = (1 - p) * states["00"][metric] + p * states["11"][metric]
        independent = (
            (1 - p) ** 2 * states["00"][metric]
            + p * (1 - p) * (states["01"][metric] + states["10"][metric])
            + p**2 * states["11"][metric]
        )
        result[metric] = {
            k: round(v / states["off"]["trials"], 8)
            for k, v in (("single", single), ("unchanged", same), ("independent", independent))
        }
    return result


def evaluate(rows):
    nulls = {}
    raw = defaultdict(Counter)
    totals = {hot: defaultdict(Counter) for hot in (25, 100)}
    for tag, control, _, _, _, direct, genuine, other in rows:
        if control not in nulls:
            nulls[control] = verdicts(genuine, direct)
            for mode, v in zip(("single", "split"), nulls[control], strict=True):
                raw[0, mode].update(outcome(v))
        for rate in (5, 10):
            sample = route(genuine, other, tag, rate, (True, True))
            for mode, v in zip(("single", "split"), verdicts(sample, direct), strict=True):
                raw[rate, mode].update(outcome(v))
        for hot, states in totals.items():
            single, split = nulls[control]
            states["off"].update(outcome(single))
            states["00"].update(outcome(split))
            for bits in ("01", "10", "11"):
                sample = route(genuine, other, tag, hot, [flag == "1" for flag in bits])
                whole, spaced = verdicts(sample, direct)
                if bits == "11":
                    states["on"].update(outcome(whole))
                states[bits].update(outcome(spaced))
    if not nulls:
        raise ValueError("No matched trials")
    return {
        "stationary": [dict(rate=k, mode=m, **v) for (k, m), v in sorted(raw.items())],
        "states": totals,
        "intermittent": [
            dict(rate=rate, hot=hot, **expected(states, rate, hot))
            for hot, states in totals.items()
            for rate in (5, 10)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument(
        "--cohort", choices=("original", "cross", "other", "external"), default="original"
    )
    parser.add_argument("--seed", type=int, default=640317)
    parser.add_argument("--seeds", type=int, default=50)
    args = parser.parse_args()
    if args.dataset:
        rows = observed(args.dataset, args.languages.split("-"), args.cohort, args.seed)
    elif args.cohort in ("original", "cross") and args.seeds > 0:
        rows = synthetic(args.cohort, args.seed, args.seeds)
    else:
        parser.error("Simulation requires positive --seeds and original or cross")
    print(json.dumps(evaluate(rows), indent=2, sort_keys=True))
