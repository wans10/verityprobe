"""No-network V3 short-answer stress test. No change to verification decisions."""

import argparse
import json
from collections import Counter
from itertools import combinations
from math import fsum
from random import Random

from benchmarks.sibling_direction import rows, split
from benchmarks.substitution_plan import EXPERIMENTAL_TIERS, VERSIONS
from verityprobe.cross_provider import V3
from verityprobe.library import decode_release
from verityprobe.sibling import LIMIT, STANDARD, paired_evidence
from verityprobe.stats import (
    _distribution_status,
    compare_single_token_profiles,
    jensen_shannon_divergence,
)

KEYS = sorted(STANDARD)


def distances(query, ref):
    return [jensen_shannon_divergence(query[k].counts, ref[k].counts) for k in KEYS]


def candidate(query, claim, controls):
    """Scoring has no access to the held-out source or the expected direction."""
    if len(controls) != 4 or claim not in controls:
        raise ValueError("A complete four-model panel is required")
    gaps = {name: distances(query, ref) for name, ref in controls.items()}
    winner = min(gaps, key=lambda name: fsum(gaps[name]))
    if winner == claim:
        return None
    for name, values in gaps.items():
        if name == winner:
            continue
        # The two most favorable questions give the worst surviving margin.
        if fsum(sorted(x - y for x, y in zip(values, gaps[winner], strict=True))[:-2]) <= 1e-12:
            return None
    test = paired_evidence(query, controls[claim], controls[winner], n=5)
    if (
        test.get("reason") == "other"
        and test["toward_other_p"] <= LIMIT / 3
        and test["toward_claim_p"] >= 0.05
    ):
        return winner
    return None


def score(query, claim, controls):
    test = compare_single_token_profiles(query, controls[claim], n_permutations=999)
    if not test.get("sufficient_data") or test.get("paired_answers") != 90:
        raise ValueError("Missing held-out short answers")
    baseline = _distribution_status(test) in ("warn", "fail")
    return baseline, candidate(query, claim, controls)


def record(counts, result, expected):
    base, lead = result
    counts["cases"] += 1
    counts["short_shift"] += int(base)
    counts["direction"] += int(lead is not None)
    counts["extra"] += int(not base and lead is not None)
    counts["wrong_direction"] += int(lead is not None and lead != expected)
    counts["neither"] += int(not base and lead is None)


def evaluate(rounds=20, seed=20270102):
    if type(rounds) is not int or not 1 <= rounds <= 500:
        raise ValueError("Expected 1 to 500 rounds")
    bundle = decode_release(V3.read_bytes())
    by_id = {r.model_id: r for r in bundle.profiles}
    if (
        bundle.version != 3
        or len(bundle.profiles) != 12
        or set(by_id) != {m for group in EXPERIMENTAL_TIERS.values() for m in group}
    ):
        raise ValueError("Unexpected signed panel")
    results = []
    for provider, models in EXPERIMENTAL_TIERS.items():
        if any(
            by_id[m].provider != provider
            or by_id[m].sampling_settings != by_id[models[0]].sampling_settings
            for m in models
        ):
            raise ValueError("Incomparable controls")
        rng = Random(f"p0/{seed}/{provider}")
        pairs = list(combinations(models, 2))
        totals = {(a, b): Counter() for a, b in pairs}
        normal = {a: Counter() for a in models}
        partial = Counter()
        for _ in range(rounds):
            controls, queries = {}, {}
            for m in models:
                left, right = split(by_id[m], rng)
                controls[m], queries[m] = rows(left), rows(right)
            for m in models:
                record(normal[m], score(queries[m], m, controls), None)
            for a, b in pairs:
                record(totals[a, b], score(queries[b], a, controls), b)
                # Select the two strongest changes from the calibration side only.
                ds = distances(controls[a], controls[b])
                top = sorted(range(len(KEYS)), key=ds.__getitem__, reverse=True)[:2]
                stress = dict(queries[a])
                for i in top:
                    stress[KEYS[i]] = queries[b][KEYS[i]]
                record(partial, score(stress, a, controls), None)
        results.append(
            dict(
                provider=provider,
                normal=normal,
                two_rows=partial,
                downgrade=[dict(claim=a, source=b, **v) for (a, b), v in totals.items()],
            )
        )
    return dict(
        seed=seed,
        rounds=rounds,
        requests=0,
        library=bundle.version,
        short_only=True,
        answers_per_side=90,
        providers=results,
        missing_versions=[m for pair in VERSIONS for m in pair if m not in by_id],
    )


def check_result(result: dict) -> None:
    """Check only reproducibility and safety invariants for CI.

    The signed distributions are research material, so this deliberately does
    not turn a synthetic detection rate into a release threshold.  It does
    protect the two properties that must hold before a future algorithm change
    is considered: a normal split cannot produce a directional lead, and
    changing only two questions cannot produce one either.
    """
    if (
        result.get("library") != 3
        or result.get("requests") != 0
        or result.get("answers_per_side") != 90
        or result.get("missing_versions")
        != ["claude-sonnet-5-5", "claude-opus-5-5"]
    ):
        raise AssertionError("unexpected P0 holdout metadata")
    if len(result.get("providers", ())) != len(EXPERIMENTAL_TIERS):
        raise AssertionError("P0 holdout provider count changed")
    for row in result["providers"]:
        provider = row.get("provider")
        if provider not in EXPERIMENTAL_TIERS:
            raise AssertionError(f"unexpected provider: {provider!r}")
        rounds = result["rounds"]
        normal = row.get("normal", {})
        if set(normal) != set(EXPERIMENTAL_TIERS[provider]):
            raise AssertionError(f"normal control inventory changed for {provider}")
        for model, counts in normal.items():
            if counts.get("cases") != rounds or counts.get("direction") != 0:
                raise AssertionError(f"normal split produced a direction: {provider}/{model}")
        partial = row.get("two_rows", {})
        if (
            partial.get("cases") != rounds * 6
            or partial.get("direction") != 0
            or partial.get("wrong_direction") != 0
        ):
            raise AssertionError(f"two-question stress test produced a direction: {provider}")
        directions = row.get("downgrade", [])
        if len(directions) != 6 or any(item.get("cases") != rounds for item in directions):
            raise AssertionError(f"downgrade matrix changed for {provider}")
        # Gemini has an explicitly documented near-neighbour attribution
        # failure.  Keep reporting it, but never let a new wrong direction
        # appear silently for the better-separated Claude or GPT controls.
        if provider != "gemini" and any(item.get("wrong_direction") for item in directions):
            raise AssertionError(f"wrong downgrade direction for {provider}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--seed", type=int, default=20270102)
    p.add_argument("--check", action="store_true", help="fail on offline safety invariant regressions")
    options = p.parse_args()
    result = evaluate(options.rounds, options.seed)
    if options.check:
        check_result(result)
    print(json.dumps(result, indent=2, sort_keys=True))
