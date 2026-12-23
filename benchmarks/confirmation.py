"""Compare the original and pilot-weighted retest on identical fresh samples."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from verityprobe.models import ProtocolDNA
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.routing import (
    FOLLOWUP_REPEATS,
    confirm_routing,
    confirmation_threshold,
    followup_probes,
    routing_test,
)
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .panel_selection import UNSEEN, UNSEEN_PAIRS
    from .panel_simulation import PAIRS, draw, original_alert, wrap
    from .public_fingerprints import load_samples
else:
    from panel_selection import UNSEEN, UNSEEN_PAIRS
    from panel_simulation import PAIRS, draw, original_alert, wrap
    from public_fingerprints import load_samples

RATES = (0, 5, 10, 25)
CROSS_PAIRS = (("sim-qwen-max", "sim-glm-4"), ("sim-doubao-pro", "sim-kimi-k2"))
STATUSES = (
    "initial_before",
    "initial_after",
    "triggered_before",
    "triggered_after",
    "initial_inconclusive",
    "unusable_before",
    "unusable_after",
    "before",
    "after",
    "gained",
    "lost",
)


def trial(first, reference, fresh, direct, *, public=False, staged=False):
    # Only measure the incremental screen. No token usage, library, timing,
    # style, tails or task scores, so other layers cannot preempt this test.
    short = compare_single_token_profiles(first, reference)
    if not short["sufficient_data"]:
        return {"initial_inconclusive": 1}
    screen = routing_test(first, reference)
    short["routing"] = screen
    is_alert = fuse_verification_verdict(short, {}, {}, ProtocolDNA())[0] != "VERIFIED_GENUINE"
    was_alert = is_alert if staged else original_alert(short)
    row = Counter(initial_before=int(was_alert), initial_after=int(is_alert))
    borderline = confirmation_threshold(screen.get("permutation_p")) is not None
    keys = list(first) if public else followup_probes(short)
    if borderline and keys and not (was_alert and is_alert):
        t = {k: fresh[k] for k in keys}
        r = {k: direct[k] for k in keys}
        valid = compare_single_token_profiles(t, r, n_permutations=1)["sufficient_data"]
        for label, already, prior in (("before", was_alert, None), ("after", is_alert, reference)):
            if already:
                continue
            row["triggered_" + label] = 1
            if not valid:
                test = {}
            elif staged and label == "after":
                test = confirm_routing(
                    t, r, None, pilot_reference=reference, pilot_p=screen["permutation_p"]
                )
            else:
                test = routing_test(t, r, pilot_reference=reference if staged else prior)
            row["unusable_" + label] = int(not test.get("available"))
            row[label] = int(test.get("suspect", False))
    before = was_alert or row["before"]
    after = is_alert or row["after"]
    row.update(gained=int(after and not before), lost=int(before and not after))
    return row


def simulate(seeds, *, null_only=False, start=0, staged=False, pairs=PAIRS):
    rates = (0,) if null_only else RATES
    if seeds < 1:
        raise ValueError("Need at least one seed")
    for depth in ("quick", "standard"):
        prompts, n = get_probes_for_depth(depth)
        for claimed, alt in pairs:
            for i in range(start, start + seeds):
                # Use independent streams for the first and fresh batches.
                streams = []
                for label, count in (("pilot", n), ("fresh", FOLLOWUP_REPEATS)):
                    tag = f"confirmation-v1:{depth}:{claimed}:{i}:{label}"
                    direct = {}
                    batches = {rate: {} for rate in rates}
                    for probe in prompts:
                        k = probe.probe_id
                        direct[k] = wrap(k, draw(claimed, k, tag + "/official", count))
                        base = draw(claimed, k, tag + "/original", count)
                        extra = draw(alt, k, tag + "/other", count)
                        rng = random.Random(tag + k)
                        routes = [rng.random() for _ in range(count)]
                        for rate in rates:
                            batches[rate][k] = wrap(
                                k,
                                [
                                    extra[j] if u < rate / 100 else base[j]
                                    for j, u in enumerate(routes)
                                ],
                            )
                    streams.append((direct, batches))
                for rate in rates:
                    (ref, first), (direct, fresh) = streams
                    yield depth, rate, trial(first[rate], ref, fresh[rate], direct, staged=staged)


def _split(profile, key):
    d = profile.single_token[key]
    values = sorted(Counter(d.counts).elements())
    values += [""] * (d.total_trials - len(values))
    random.Random(f"split:{profile.profile_id}:{key}").shuffle(values)
    return values


def public_trials(dataset, lang, *, staged=False):
    refs, targets, _ = load_samples(dataset, lang, families=UNSEEN)
    by_id = {p.model_id: p for p in refs}
    for claimed, other in UNSEEN_PAIRS:
        for a in (p for p in targets if p.family == claimed):
            ref = by_id[a.model_id]
            rng = random.Random("confirm:" + a.model_id)
            keys = rng.sample(sorted(ref.single_token), 10)
            for b in [None, *(p for p in targets if p.family == other)]:
                rng = random.Random(f"confirm:{a.model_id}:{b.model_id if b else 'same'}")
                routes = {k: [rng.random() for _ in range(15)] for k in keys}
                for rate in RATES:
                    if (b is None) != (rate == 0):
                        continue
                    first, base, fresh, direct = {}, {}, {}, {}
                    for k in keys:
                        aa, rr = _split(a, k), _split(ref, k)
                        bb = _split(b, k) if b else aa
                        target = [
                            bb[j] if u < rate / 100 else aa[j] for j, u in enumerate(routes[k])
                        ]
                        first[k], base[k] = wrap(k, target[:5]), wrap(k, rr[:5])
                        fresh[k], direct[k] = wrap(k, target[5:]), wrap(k, rr[5:])
                    yield lang, rate, trial(first, base, fresh, direct, public=True, staged=staged)


def totals(rows):
    counts = {}
    for group, rate, row in rows:
        record = counts.setdefault((group, rate), Counter())
        record["trials"] += 1
        record.update(row)
    return [
        dict(
            group=group,
            rate=rate,
            trials=c["trials"],
            total_before=c["initial_before"] + c["before"],
            total_after=c["initial_after"] + c["after"],
            **{k: c[k] for k in STATUSES},
        )
        for (group, rate), c in counts.items()
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=250)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--null-only", action="store_true", help="Simulate the unmodified relay only"
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Compare the staged rule with 1c8c4e0. Omit to replay the previous comparison.",
    )
    parser.add_argument(
        "--cross", action="store_true", help="Use synthetic Qwen/GLM and Doubao/Kimi pairs"
    )
    args = parser.parse_args()
    if args.dataset and (args.null_only or args.cross):
        parser.error("--null-only and --cross are for simulations")
    if args.dataset:
        rows = [
            row
            for lang in ("en-zh", "ar-ru")
            for row in totals(public_trials(args.dataset, lang, staged=args.staged))
        ]
    else:
        rows = totals(
            simulate(
                args.seeds,
                null_only=args.null_only,
                start=args.start,
                staged=args.staged,
                pairs=CROSS_PAIRS if args.cross else PAIRS,
            )
        )
    print(json.dumps(rows, indent=2))
