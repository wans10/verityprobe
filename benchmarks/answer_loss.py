"""Offline control for missing answers on a genuine target, with fixed references."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter

from verityprobe.providers import MOCK_PERSONAS

if __package__:
    from .sibling_checks import decisions, synthetic_profile
else:
    from sibling_checks import decisions, synthetic_profile


def drop_answers(profile, seed, rate):
    """Keep the original request budget and thin the valid counts within each prompt."""
    copy = profile.model_copy(deep=True)
    for key, row in copy.single_token.items():
        rng = random.Random(f"{seed}:{key}")
        original = Counter(row.counts)
        kept = Counter(answer for answer in sorted(original.elements()) if rng.random() >= rate)
        row.error_count += original.total() - kept.total()
        row.counts = dict(kept)
    return copy


def run(depth, repeats):
    names = list(MOCK_PERSONAS)
    results = {}
    for name, other in zip(names, names[1:] + names[:1], strict=True):
        for i in range(repeats):
            seed = f"answer-loss:{name}:{i}"
            reference = synthetic_profile(name, depth, seed + "-ref")
            outside = synthetic_profile(other, depth, seed + "-other")
            target = synthetic_profile(name, depth, seed + "-target")
            for rate in (0, 0.05, 0.1, 0.2):
                query = drop_answers(target, seed, rate)
                decision, _ = decisions(query, [reference, outside])
                counts = results.setdefault(rate, Counter())
                counts["queries"] += 1
                counts["correct"] += decision.family == target.family
                counts["wrong"] += decision.family not in (target.family, "unknown")
                counts["unknown"] += decision.family == "unknown"
                counts["valid_rate_mismatch"] += decision.reason == "valid_rate_mismatch"
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    print(
        json.dumps(
            {depth: run(depth, args.repeats) for depth in ("quick", "standard", "deep")}, indent=2
        )
    )
