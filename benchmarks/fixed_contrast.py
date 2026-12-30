"""Offline controls for the conditional test alone. No model calls or private answers."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from random import Random

from benchmarks.direct_substitution import _draw
from verityprobe.cross_provider import V3
from verityprobe.fixed_contrast import contrast
from verityprobe.library import decode_release
from verityprobe.sibling import STANDARD


def simulate(rounds: int, seed: int) -> dict:
    """Independently draw a fresh reference and a complete query for each public ID."""
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Use at least one round")
    release = decode_release(V3.read_bytes())
    families = defaultdict(list)
    for profile in sorted(release.profiles, key=lambda p: p.model_id):
        families[profile.family].append(profile)
    if release.version != 3 or len(families) != 3 or any(len(g) != 4 for g in families.values()):
        raise ValueError("Expected a complete V3 release")
    rng = Random(seed)
    totals = defaultdict(Counter)
    pairs = defaultdict(Counter)
    for _ in range(rounds):
        for group in families.values():
            refs = [_draw(p.single_token, rng, 1) for p in group]
            for i, p in enumerate(group):
                query = _draw(p.single_token, rng, 1)
                concentrated = _draw(p.single_token, rng, 2)
                keys = rng.sample(sorted(STANDARD), 2)
                fixed = _draw(group[(i + 1) % 4].single_token, rng, 1)

                def score(name, rows, j, refs=refs):
                    result = contrast(rows, refs[j], refs[:j] + refs[j + 1 :])
                    totals[name]["cases"] += 1
                    totals[name]["met_conditions"] += int(bool(result))
                    return bool(result)

                score("same", query, i)
                score("same_concentrated", concentrated, i)
                # Only the fixed questions differ in distribution. A positive
                # here must not be counted as detection of an entire replacement.
                for n in (1, 2):
                    subset = {**query, **{k: fixed[k] for k in keys[:n]}}
                    score(f"changed_{n}_prompts", subset, i)
                for j, claim in enumerate(group):
                    if i == j:
                        continue
                    hit = score("replacement", query, j)
                    row = pairs[claim.model_id + " -> " + p.model_id]
                    row["cases"] += 1
                    row["met_conditions"] += int(hit)
    return dict(
        seed=seed,
        rounds=rounds,
        synthetic=True,
        screen_only=True,
        requests=0,
        totals=dict(totals),
        directions=dict(pairs),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=18437)
    args = parser.parse_args()
    print(json.dumps(simulate(args.rounds, args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
