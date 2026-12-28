"""Offline numerical controls for fixed full substitutions. Never query a model."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from random import Random

from verityprobe.cross_provider import V3
from verityprobe.direct_substitution import _full_omissions, assess
from verityprobe.library import decode_release
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD
from verityprobe.stats import jensen_shannon_divergence
from verityprobe.within_provider import _shift


def _draw(source: Answers, rng: Random, exponent: int) -> Answers:
    out = {}
    for k in sorted(STANDARD):
        row = source[k]
        words = sorted(row.counts)
        weights = [row.counts[w] ** exponent for w in words]
        draws = rng.choices(words, weights, k=10)
        out[k] = row.model_copy(update={"counts": dict(Counter(draws))})
    return out


def _checks(query: Answers, refs: list[Answers]):
    varying = frozenset(k for k in STANDARD if len(query[k].counts) > 1)
    stats = []
    for ref in refs:
        if sum(query[k].counts != ref[k].counts for k in STANDARD) < 2:
            return [None] * len(refs)
        s = _shift(query, ref, varying)
        s["distance"] = math.fsum(
            jensen_shannon_divergence(query[k].counts, ref[k].counts) for k in STANDARD
        ) / len(STANDARD)
        stats.append(s)
    return [
        assess(
            row,
            stats[:i] + stats[i + 1 :],
            varying_choices=len(varying & CHOICES),
            varying_other=len(varying & OTHER),
        )
        for i, row in enumerate(stats)
    ]


def simulate(rounds: int, seed: int) -> dict:
    """Estimate screen behavior only, conditional on valid tasks and compatible settings."""
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Use at least one round")
    groups = defaultdict(list)
    release = decode_release(V3.read_bytes())
    for p in sorted(release.profiles, key=lambda p: p.model_id):
        groups[p.family].append(p.single_token)
    if release.version != 3 or len(groups) != 3 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Expected a full V3 panel")
    rng = Random(seed)
    counts = defaultdict(Counter)
    for _ in range(rounds):
        for sources in groups.values():
            refs = [_draw(source, rng, 1) for source in sources]
            for actual, source in enumerate(sources):
                for exponent, condition in ((1, "ordinary"), (2, "concentrated")):
                    query = _draw(source, rng, exponent)
                    for claim, decision in enumerate(_checks(query, refs)):
                        row = counts[condition + ("_same" if claim == actual else "_substitution")]
                        row["cases"] += 1
                        if not decision:
                            continue
                        row["previous_flags"] += int(decision["triggered"])
                        lead = decision["lead_index"]
                        if lead is not None:
                            row["leads"] += 1
                            index = lead + int(lead >= claim)
                            row["wrong_leads"] += int(index != actual)
                            if not decision["triggered"]:
                                varying = frozenset(k for k in STANDARD if len(query[k].counts) > 1)
                                result = _full_omissions(query, refs[claim], refs[index], varying)
                                if result:
                                    row["added"] += 1
                                    row["added_wrong_leads"] += int(index != actual)
                        row["flags"] = row["previous_flags"] + row["added"]
    return dict(
        synthetic=True, requests=0, rounds=rounds, seed=seed, screen_only=True, counts=dict(counts)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=314159)
    args = parser.parse_args()
    print(json.dumps(simulate(args.rounds, args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
