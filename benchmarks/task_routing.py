"""Offline count-only stress test on the signed V2 hard panel. No requests or answer decoding."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from itertools import combinations, permutations

from verityprobe.library import BUNDLED, decode_release
from verityprobe.task_routing import task_routing

V2 = "f06553a8f59959ce3476153238b2650050510990f1a183d7e8ceb26965872bec"


def measure(refs, ref, changes, *, usage=True):
    target = ref.model_copy(deep=True)
    for pid, value in changes.items():
        target.hard_probes.results[pid].prompt_tokens = value
    target.tokenizer.available = usage
    # Only count information is changed. The coded query cannot produce score or style votes.
    info = task_routing(target, ref, refs)
    signals = info["hard"]["signals"]
    if set(signals) - {"context", "token_counts", "alternate_counts"}:
        raise ValueError("Unexpected signal")
    return signals[0] if signals else "limited"


def run(seed=202612251):
    raw = BUNDLED.read_bytes()
    if hashlib.sha256(raw).hexdigest() != V2:
        raise ValueError("This experiment requires the original V2 release")
    refs = decode_release(raw).profiles
    results = {}

    def record(case, result):
        results.setdefault(case, Counter())[result] += 1

    rng = random.Random(seed)
    extra_rng = random.Random(seed + 912)
    for p in refs:
        counts = {k: r.prompt_tokens for k, r in sorted(p.hard_probes.results.items())}
        if len(counts) != 4 or not all(counts.values()):
            raise ValueError("Four input counts required")
        for offset in (-12, 0, 12, 64, 512):
            record("uniform", measure(refs, p, {k: v + offset for k, v in counts.items()}))
        for noise in (4, 12, 24, 32, 64):
            for _ in range(100):
                record(
                    f"jitter_{noise}",
                    measure(
                        refs,
                        p,
                        {
                            k: v + (rng if noise <= 24 else extra_rng).randint(-noise, noise)
                            for k, v in counts.items()
                        },
                    ),
                )
    for ref, donor in permutations(refs, 2):
        family = "same" if ref.family == donor.family else "different"
        counts = {k: r.prompt_tokens for k, r in sorted(donor.hard_probes.results.items())}
        for n in range(1, 5):
            for keys in combinations(counts, n):
                record(f"{family}_{n}", measure(refs, ref, {k: counts[k] for k in keys}))
        record(f"{family}_unmetered", measure(refs, ref, counts, usage=False))
        for missing in counts:
            record(f"{family}_missing_one", measure(refs, ref, {**counts, missing: None}))
    return {
        name: {"total": sum(c.values()), "review": c["context"] + c["alternate_counts"], **c}
        for name, c in sorted(results.items())
    }


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
