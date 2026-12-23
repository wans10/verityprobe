"""Offline paired replay of a prespecified alternative on 180 + 180 attempts.

Public samples from T. Bruckner, Zenodo 21278557, CC BY 4.0. The labels are
requests. All substitutions and choices of prior are simulated.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from verityprobe.models import ProtocolDNA
from verityprobe.probe_quality import usable_row
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.routing import family_counts, routing_test
from verityprobe.stats import compare_single_token_profiles, fuse_verification_verdict

if __package__:
    from .history_weighting import ALERTS, PUBLIC_PAIRS, SIM_PAIRS, mix, profile, public_panel
    from .panel_simulation import draw
    from .transfer_gap import label_pairs
else:
    from history_weighting import ALERTS, PUBLIC_PAIRS, SIM_PAIRS, mix, profile, public_panel
    from panel_simulation import draw
    from transfer_gap import label_pairs


def compare(target, direct, bank, matched, wrong, *, single=False):
    counts = Counter(trials=1)
    nominees = (("matched", matched), ("wrong", wrong))
    for name, prior in nominees:
        usable = sum(
            usable_row(k, prior.single_token[k])
            for k in direct.single_token.keys() & prior.single_token.keys()
        )
        counts[name + "_eligible"] = int(usable >= max(10, 0.8 * len(direct.single_token)))
    short = compare_single_token_profiles(target, direct.single_token)
    if not short["sufficient_data"]:
        counts["inconclusive"] = 1
        return counts

    def alert(screen):
        return (
            fuse_verification_verdict({**short, "routing": screen}, {}, {}, ProtocolDNA())[0]
            in ALERTS
        )

    def baseline(groups):
        return int(alert(routing_test(target, direct.single_token, groups, supplemental=True)))

    counts["empty"] = baseline({})
    if not single:
        counts["baseline"] = baseline(bank)
    for name, prior in nominees:
        groups = family_counts(direct, [prior]) if single else bank
        if single:
            base = counts[name + "_base"] = baseline(groups)
        else:
            base = counts["baseline"]
        screen = routing_test(
            target, direct.single_token, groups, supplemental=True, contrast=prior.single_token
        )
        flagged = alert(screen)
        counts[name] = int(flagged)
        used = screen.get("contrast", {}).get("available", False)
        counts[name + "_used"] = int(used)
        counts[name + "_base_used"] = int(used and base)
        counts[name + "_alerts_used"] = int(used and flagged)
        counts[name + "_gained"] = int(flagged and not base)
        counts[name + "_lost"] = int(base and not flagged)
    return counts


def control(archive, name, other, tag, *, sibling=False):
    """Choose one wrong alternative without consulting any sampled replies."""
    excluded = {archive[name].family, archive[other].family}
    if sibling:
        pool = sorted(
            k for k, p in archive.items() if k != other and p.family == archive[other].family
        )
    else:
        pool = sorted(k for k, p in archive.items() if p.family not in excluded)
    if not pool:
        raise ValueError("No eligible control ID")
    return random.Random(f"wrong:{tag}").choice(pool)


def public(path, languages, seed, cohort):
    labels, _, take = public_panel(path, languages, seed)
    # Freeze all prior responses before selecting live slots. Do not search
    # across nominated IDs after seeing a result.
    archive = {m: profile(m, f, take(m, 0), "prior") for m, f in sorted(labels.items())}
    groups = PUBLIC_PAIRS if cohort == "all" else [cohort]
    for group in groups:
        for name, other in label_pairs(labels, group, seed):
            tag = f"contrast:{seed}:{name}:{other}"
            yield name, tag, name, other, archive, take(name, 10), take(name, 20), take(other, 20)


def synthetic(start, seeds, cohort):
    if seeds < 1:
        raise ValueError("Need a positive seed count")
    prompts, n = get_probes_for_depth("standard")
    pairs = SIM_PAIRS["original"] + SIM_PAIRS["cross"] if cohort == "all" else SIM_PAIRS[cohort]
    for name, other in pairs:
        for seed in range(start, start + seeds):
            tag = f"contrast:{seed}:{name}:{other}"

            def take(label, split, tag=tag):
                return {p.probe_id: draw(label, p.probe_id, f"{tag}:{split}", n) for p in prompts}

            archive = {
                m: profile(m, meta["family"], take(m, "prior"), "prior")
                for m, meta in MOCK_PERSONAS.items()
            }
            yield (
                tag,
                tag,
                name,
                other,
                archive,
                take(name, "direct"),
                take(name, "relay"),
                take(other, "substitute"),
            )


def substitution_counts(substitute, tag, rate):
    # Reuse the identical per-prompt routing stream on indicator labels.
    # Missing replies still consume their scheduled slot.
    blank = {key: [""] * len(row) for key, row in substitute.items()}
    indicators = {
        key: ["answered" if value else "missing" for value in row]
        for key, row in substitute.items()
    }
    counts = Counter()
    for row in mix(blank, indicators, tag, rate).values():
        counts.update(row.counts)
    return counts.total(), counts["answered"]


def evaluate(rows, rates, *, single=False, sibling=False):
    totals = defaultdict(Counter)
    seen = set()
    rates = sorted(set(rates))
    for key, tag, name, other, archive, direct, genuine, substitute in rows:
        alt = control(archive, name, other, tag, sibling=sibling)
        ref = profile(name, archive[name].family, direct, "direct")
        groups = {} if single else family_counts(ref, list(archive.values()))
        for rate in rates:
            if rate == 0 and key in seen:
                continue
            seen.add(key)
            target = mix(genuine, substitute, tag, rate)
            outcome = compare(target, ref, groups, archive[other], archive[alt], single=single)
            if rate:
                slots, valid = substitution_counts(substitute, tag, rate)
                outcome.update(
                    routed=slots, answered=valid, no_route=int(not slots), no_answer=int(not valid)
                )
                if valid:
                    for key_name in ("matched", "baseline", "inconclusive", "wrong"):
                        if key_name in outcome:
                            outcome[key_name + "_with_answers"] = outcome[key_name]
            totals[rate].update(outcome)
    if not totals:
        raise ValueError("No comparisons")
    return [dict(rate=k, **v) for k, v in sorted(totals.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--sibling", action="store_true", help="Wrong ID from the actual alternative family"
    )
    parser.add_argument("--single", action="store_true", help="Enroll just the nominated ID")
    parser.add_argument(
        "--languages", choices=("en-zh", "ar-ru", "zh-ru", "en-ar"), default="en-zh"
    )
    parser.add_argument(
        "--cohort", choices=("original", "cross", "other", "reverse", "all"), default="all"
    )
    parser.add_argument("--seed", type=int, default=472181)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument(
        "--rates", type=int, nargs="+", choices=(0, 5, 10, 25, 100), default=(0, 5, 10, 25)
    )
    args = parser.parse_args()
    if args.sibling and not args.dataset:
        parser.error("Siblings require public data")
    if args.dataset and args.cohort != "reverse":
        source = public(args.dataset, args.languages.split("-"), args.seed, args.cohort)
    elif not args.dataset and args.cohort != "other":
        source = synthetic(args.seed, args.seeds, args.cohort)
    else:
        parser.error("Use other for public data and reverse for simulations only")
    print(
        json.dumps(
            evaluate(source, args.rates, single=args.single, sibling=args.sibling),
            indent=2,
            sort_keys=True,
        )
    )
