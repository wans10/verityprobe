"""Offline, paired crossover on public short answers. Run from the repository root."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from verityprobe.models import ProtocolDNA, SingleTokenDistribution
from verityprobe.routing import family_counts, routing_test
from verityprobe.stats import (
    compare_single_token_profiles,
    compute_api_tail_audit,
    fuse_verification_verdict,
)

if __package__:
    from .public_fingerprints import load_samples
else:
    from public_fingerprints import load_samples

RATES = (0, 5, 10, 15, 25, 50, 75, 100)
PAIRS = (("openai", "deepseek"), ("anthropic", "kimi"))
PROMPTS, REPEATS = 18, 12


def sample_trials(refs, targets, seed, rates=RATES, *, random_routes=False, pairs=PAIRS):
    """One fixed set of draws per pair. Rates never change the reference or probe set."""
    rng = random.Random(seed)
    by_id = {r.model_id: r for r in refs}

    def draw(profile, key):
        tokens = Counter(profile.single_token[key].counts).elements()
        return rng.sample(list(tokens), REPEATS)

    def wrap(key, tokens):
        return SingleTokenDistribution(
            probe_id=key, counts=dict(Counter(tokens)), total_trials=REPEATS
        )

    for declared, substitute in pairs:
        for a, b in itertools.product(
            sorted((p for p in targets if p.family == declared), key=lambda p: p.model_id),
            sorted((p for p in targets if p.family == substitute), key=lambda p: p.model_id),
        ):
            ref = by_id[a.model_id]
            common = sorted(
                k
                for k in ref.single_token
                if all(
                    k in p.single_token and sum(p.single_token[k].counts.values()) >= REPEATS
                    for p in (ref, a, b)
                )
            )
            if len(common) < PROMPTS:
                continue
            keys = rng.sample(common, PROMPTS)
            base, draws = {}, {}
            for k in keys:
                base[k] = wrap(k, draw(ref, k))
                draws[k] = draw(a, k), draw(b, k)
            # Separate random streams keep the historical 0/25/100 replay identical.
            routes = random.Random(f"{seed}:{a.model_id}:{b.model_id}")
            uniforms = [[routes.random() for _ in range(REPEATS)] for _ in keys]
            order = routes.sample(range(PROMPTS), PROMPTS)
            for rate in rates:
                whole, extra = divmod(round(PROMPTS * REPEATS * rate / 100), PROMPTS)
                batch = {}
                replaced = 0
                for i, k in enumerate(keys):
                    n = (
                        sum(u < rate / 100 for u in uniforms[i])
                        if random_routes
                        else whole + int(order[i] < extra)
                    )
                    left, right = draws[k]
                    batch[k] = wrap(k, left[n:] + right[:n])
                    replaced += n
                yield ref, b, rate, replaced, base, batch


def verdict(short, tail):
    return fuse_verification_verdict(short, {}, {}, ProtocolDNA(), api_tail_cmp=tail)[0]


def summarize(cases):
    rows = []
    for rate in sorted({c["rate"] for c in cases}):
        subset = [c for c in cases if c["rate"] == rate]
        row = {"rate": rate, "n": len(subset)}
        for mode in subset[0]["verdicts"]:
            counts = Counter(c["verdicts"][mode] for c in subset)
            row[mode] = dict(
                alerts=counts["SUSPICIOUS_MODIFIED"] + counts["FAKE_SPOOFED"],
                passed=counts["VERIFIED_GENUINE"],
                inconclusive=counts["INCONCLUSIVE"],
            )
        rows.append(row)
    return rows


def evaluate(path, languages, seed, rates=RATES, *, random_routes=False):
    refs, targets, size = load_samples(path, languages)
    banks = {}
    cases = []
    for ref, alt, rate, replaced, base, batch in sample_trials(
        refs, targets, seed, rates, random_routes=random_routes
    ):
        if ref.model_id not in banks:
            banks[ref.model_id] = family_counts(ref, refs)
        short = compare_single_token_profiles(batch, base)
        tail = compute_api_tail_audit(batch, base) if short["sufficient_data"] else {}
        results = {"original": verdict(short, tail)}
        diagnostics = {}
        for mode, bank in (("single", {}), ("library", banks[ref.model_id])):
            test = routing_test(batch, base, bank) if short["sufficient_data"] else {}
            results[mode] = verdict({**short, "routing": test}, tail)
            diagnostics[mode] = test
        cases.append(
            dict(
                pair=f"{ref.family}-{alt.family}",
                declared=ref.model_id,
                alternative=alt.model_id,
                rate=rate,
                replaced=replaced,
                verdicts=results,
                routing=diagnostics,
                jsd_p=short["permutation_p"],
                tail=tail.get("partial_substitution_suspect"),
            )
        )
    if not cases:
        raise ValueError("No pairs have enough matched observations")
    return dict(
        source="Tomáš Bruckner, Zenodo 21278557, CC BY 4.0, OpenRouter labels",
        languages=languages,
        seed=seed,
        random_routes=random_routes,
        sample=size,
        prompts=PROMPTS,
        repeats=REPEATS,
        summary=summarize(cases),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--rates", type=int, choices=range(101), nargs="+", default=RATES)
    parser.add_argument("--random-routes", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                args.dataset,
                args.languages,
                args.seed,
                sorted(set(args.rates)),
                random_routes=args.random_routes,
            ),
            indent=2,
        )
    )
