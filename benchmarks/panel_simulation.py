"""Synthetic paired comparison using built-in answer distributions and prompt IDs."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from verityprobe.models import FingerprintProfile, SingleTokenDistribution
from verityprobe.probes.single_token import (
    PROBE_BY_ID,
    get_probes_for_depth,
    normalize_single_token_answer,
)
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.routing import family_counts, routing_test
from verityprobe.stats import compare_single_token_profiles

if __package__:
    from .selection import verification_panel
else:
    from selection import verification_panel

PAIRS = (("sim-gpt-flagship", "sim-deepseek-v3"), ("sim-claude-flagship", "sim-kimi-k2"))


def draw(persona, key, seed, n):
    d = MOCK_PERSONAS[persona]["single_token"][key]
    values = random.Random(f"{seed}:{persona}:{key}").choices(
        list(d), weights=list(d.values()), k=n
    )
    return [normalize_single_token_answer(key, value) for value in values]


def wrap(key, answers):
    counts = Counter(filter(None, answers))
    return SingleTokenDistribution(
        probe_id=key,
        counts=dict(counts),
        total_trials=len(answers),
        error_count=len(answers) - counts.total(),
    )


def enroll(name):
    return FingerprintProfile(
        profile_id=name,
        model_id=name,
        display_name=name,
        provider="mock",
        family=MOCK_PERSONAS[name]["family"],
        source="demo",
        single_token={k: wrap(k, draw(name, k, "library", 20)) for k in PROBE_BY_ID},
    )


def original_alert(short):
    """Frozen 86f1d3a short-answer alert with no timing, tails or other layers."""
    screen = short["routing"]
    limit = 0.005 if screen["available"] else 0.015
    return bool(
        screen.get("suspect") or (short["permutation_p"] <= limit and short["excess_jsd"] >= 0.04)
    )


def compare(tgt, ref, groups):
    short = compare_single_token_profiles(tgt, ref)
    if not short["sufficient_data"]:
        return "INCONCLUSIVE"
    short["routing"] = routing_test(tgt, ref, groups)
    return "alert" if original_alert(short) else "pass"


def evaluate(seeds=40, null_only=False):
    rates = (0,) if null_only else (0, 5, 10, 25, 100)
    if seeds < 1:
        raise ValueError("Need at least one seed")
    library = [enroll(name) for name in MOCK_PERSONAS]
    counts = Counter()
    for claimed, other in PAIRS:
        reference = next(p for p in library if p.model_id == claimed)
        groups = family_counts(reference, library)
        for depth in ("quick", "standard"):
            prompts, n = get_probes_for_depth(depth)
            default = [p.probe_id for p in prompts]
            selected = (
                verification_panel(
                    library,
                    depth=depth,
                    family=reference.family,
                    claimed_id=claimed,
                    relay_id=claimed,
                    simulated=True,
                    settings={},
                )
                or default
            )
            for seed in range(seeds):
                rng = random.Random(f"routes:{seed}:{claimed}:{depth}")
                routes = [[rng.random() for _ in range(n)] for _ in default]
                keys = set(selected) | set(default)
                base = {k: wrap(k, draw(claimed, k, f"ref:{seed}", n)) for k in keys}
                genuine = {k: draw(claimed, k, f"test:{seed}", n) for k in keys}
                alt = {k: draw(other, k, f"test:{seed}", n) for k in keys}
                for rate in rates:
                    for mode, panel in (("default", default), ("selected", selected)):
                        tgt = {
                            k: wrap(
                                k,
                                [
                                    alt[k][j] if u < rate / 100 else genuine[k][j]
                                    for j, u in enumerate(routes[i])
                                ],
                            )
                            for i, k in enumerate(panel)
                        }
                        status = compare(tgt, {k: base[k] for k in panel}, groups)
                        counts[depth, rate, mode, status] += 1
    return [
        {
            "depth": depth,
            "rate": rate,
            "mode": mode,
            "n": len(PAIRS) * seeds,
            "alerts": counts[depth, rate, mode, "alert"],
            "inconclusive": counts[depth, rate, mode, "INCONCLUSIVE"],
        }
        for depth in ("quick", "standard")
        for rate in rates
        for mode in ("default", "selected")
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--null-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.seeds, args.null_only), indent=2))
