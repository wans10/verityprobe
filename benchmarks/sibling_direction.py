"""Offline paired splits of the six signed v1 references. No model calls or reply decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter

from verityprobe.coded import CodedRow
from verityprobe.library import LEGACY_BUNDLE, decode_release
from verityprobe.routing import routing_test
from verityprobe.sibling import STANDARD, paired_evidence
from verityprobe.stats import _distribution_status, compare_single_token_profiles

V1 = "26d1bb8141d4f0d5d4c2c3206650a827b6c9bb0c2a346bd4e1919ee46def896c"
POSITIONS = (0, 5, 9, 23, 45, 90)


def split(profile, rng):
    """Split ten observations once per prompt, before any labels are mixed."""
    held, test = {}, {}
    for k in sorted(STANDARD):
        words = sorted(Counter(profile.single_token[k].counts).elements())
        if len(words) != 10:
            raise ValueError("Requires ten draws per question")
        rng.shuffle(words)
        held[k], test[k] = words[:5], words[5:]
    return held, test


def rows(table):
    return {
        k: CodedRow(probe_id=k, total_trials=5, counts=dict(Counter(words)))
        for k, words in table.items()
    }


def mix(clean, donor, order, count):
    table = {k: list(words) for k, words in clean.items()}
    for key, pos in order[:count]:
        table[key][pos] = donor[key][pos]
    return rows(table)


def evaluate(claim, sibling, repeats, seed):
    if claim.sampling_settings != sibling.sampling_settings:
        return {"excluded": "settings"}
    rng = random.Random(seed)
    rates = {n: Counter() for n in POSITIONS}
    for _ in range(repeats):
        a, query = split(claim, rng)
        b, donor = split(sibling, rng)
        a, b = rows(a), rows(b)
        order = [(k, pos) for k in sorted(STANDARD) for pos in range(5)]
        rng.shuffle(order)
        for n in POSITIONS:
            test = mix(query, donor, order, n)
            data = paired_evidence(test, a, b, n=5)
            short = compare_single_token_profiles(test, a)
            if not short["sufficient_data"]:
                raise ValueError("Unexpected coverage failure")
            route = short["routing"] = routing_test(test, a, registry=True, supplemental=True)
            alert = _distribution_status(short) != "pass" or bool(route.get("suspect"))
            counts = rates[n]
            counts["trials"] += 1
            counts["baseline_alert"] += int(alert)
            counts["extra_direction_only"] += int(data["reason"] == "other" and not alert)
            counts["alert_without_other"] += int(alert and data["reason"] != "other")
            counts["unavailable"] += int(not data["available"])
            counts[data["reason"]] += 1
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=25122026)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive number of repeats")
    raw = LEGACY_BUNDLE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != V1:
        parser.error("Expected the original signed v1 data")
    refs = decode_release(raw).profiles
    result = {}
    for claim in refs:
        (sibling,) = [p for p in refs if p.family == claim.family and p is not claim]
        result[claim.model_id] = {
            "other": sibling.model_id,
            "rates": evaluate(claim, sibling, args.repeats, args.seed),
        }
    print(json.dumps({"seed": args.seed, "repeats": args.repeats, "results": result}, sort_keys=True))


if __name__ == "__main__":
    main()
