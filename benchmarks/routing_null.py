"""Synthetic null for short-answer JSD and direction only. No other layers."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from verityprobe.models import SingleTokenDistribution
from verityprobe.routing import routing_test
from verityprobe.stats import _distribution_status, compare_single_token_profiles


def evaluate(trials=1500, seed=878888):
    rng = np.random.default_rng(seed)
    counts = Counter()

    def draw(k, p):
        return {f"{k}-{i}": int(n) for i, n in enumerate(rng.multinomial(10, p)) if n}

    for _ in range(trials):
        target, ref = {}, {}
        bank = {"qwen": {}, "kimi": {}, "glm": {}}
        for k in range(18):
            probs = rng.dirichlet(np.full((k % 8) + 2, 0.65))
            for side in (target, ref):
                side[str(k)] = SingleTokenDistribution(
                    probe_id=str(k), counts=draw(k, probs), total_trials=10
                )
            for family in bank.values():
                family[str(k)] = Counter(draw(k, rng.dirichlet(np.ones(len(probs)))))
        short = compare_single_token_profiles(target, ref)
        if not short["sufficient_data"]:
            counts["inconclusive"] += 1
            continue
        for key, profiles in [("single", {}), ("multi", bank)]:
            test = routing_test(target, ref, profiles)
            status = _distribution_status({**short, "routing": test})
            counts[key + "_alert"] += int(test.get("suspect", False) or status != "pass")
            counts[key + "_route"] += int(test.get("suspect", False))
        counts["legacy"] += int(_distribution_status(short) != "pass")
    return {"seed": seed, "trials": trials, "counts": counts}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
