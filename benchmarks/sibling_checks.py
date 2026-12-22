"""Offline stress tests for model attribution. No requests or registry writes."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from verityprobe.models import FingerprintProfile
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.stats import assess_identification, rank_candidate_models

if __package__:
    from .panel_simulation import draw, wrap
    from .public_fingerprints import EXTRA_FAMILIES, FAMILIES, load_samples, records
else:
    from panel_simulation import draw, wrap
    from public_fingerprints import EXTRA_FAMILIES, FAMILIES, load_samples, records


def decisions(target, references):
    blind = target.model_copy(
        update=dict(model_id="unknown", family="unknown", profile_id="blind", display_name="blind")
    )
    _, ranking = rank_candidate_models(blind, references)
    base = assess_identification(ranking)
    recheck = assess_identification(ranking, recheck_siblings=True)
    if base.family != recheck.family or (base.model_id and base.model_id != recheck.model_id):
        raise AssertionError("Recheck changed a family or replaced an existing model decision")
    return base, recheck


def outside_registry(path, languages, *, limited, expanded=False):
    """Compare hidden labels to the seven primary families, without enrolling them."""
    prefixes = {row["model"].partition("/")[0] for row in records(path)}
    outside = prefixes - FAMILIES.keys()
    confirmation = expanded and languages in ("en-zh", "ar-ru")
    if confirmation:
        if not limited:
            raise ValueError("The confirmation split has only a standard panel")
        split = dict(standard_seed=475901, split_seed=903614)
    elif expanded:
        # Include the extra cohort as unknowns. Reverse the small split.
        split = dict(
            standard_seed=638150 if limited else None, split_seed=273481 if limited else 971225
        )
    else:
        outside -= EXTRA_FAMILIES.keys()
        split = dict(
            standard_seed=320241 if limited else None, split_seed=501034 if limited else 330501
        )
    swap = expanded and limited and not confirmation
    unseen = dict.fromkeys(outside, "unknown")
    targets = load_samples(path, languages, families=unseen, **split)[0 if swap else 1]
    refs = load_samples(path, languages, **split)[1 if swap else 0]
    counts = Counter(
        queries=len(targets), comparable=0, family_calls=0, default_ids=0, recheck_ids=0
    )
    calls = []
    reasons = Counter()
    for target in targets:
        base, extra = decisions(target, refs)
        reasons[base.reason] += 1
        counts["comparable"] += base.compared_models > 0
        counts["family_calls"] += base.family != "unknown"
        counts["default_ids"] += base.model_id is not None
        counts["recheck_ids"] += extra.model_id is not None
        if base.family != "unknown":
            calls.append(dict(requested=target.model_id, family=base.family, model=extra.model_id))
    return dict(
        languages=languages, **split, swapped=swap, counts=counts, reasons=reasons, calls=calls
    )


def synthetic_profile(name, depth, seed, alternative=None, fraction=0.0):
    probes, n = get_probes_for_depth(depth)
    answers = {}
    for probe in probes:
        key = probe.probe_id
        values = draw(name, key, seed, n)
        if alternative and fraction:
            other = draw(alternative, key, seed, n)
            rng = random.Random(f"{name}:{alternative}:{key}:{seed}")
            values = [
                b if rng.random() < fraction else a for a, b in zip(values, other, strict=True)
            ]
        answers[key] = wrap(key, values)
    return FingerprintProfile(
        profile_id=seed,
        model_id=seed,
        display_name=seed,
        family=MOCK_PERSONAS[name]["family"],
        source="demo",
        provider="mock",
        single_token=answers,
    )


def simulations(depth, repeats=45):
    """The target stays fixed. Change only the closest synthetic reference.

    Without the correct label, the first reference is a slightly altered
    distribution, so every ID call counts as an error even if the observed
    samples happen to be identical. This is a stress test of missing versions.
    """
    names = list(MOCK_PERSONAS)
    totals = {}
    for name, other in zip(names, names[1:] + names[:1], strict=True):
        for i in range(repeats):
            seed = f"mix-check:{i}"
            target = synthetic_profile(name, depth, seed + "t")
            outside = synthetic_profile(other, depth, seed + "other")
            sibling = synthetic_profile(
                name, depth, seed + "near", other, (0.15, 0.30, 0.45)[i % 3]
            )
            for missing in (False, True):
                fraction = (0.025, 0.05, 0.10)[(i // 15) % 3] if missing else 0.0
                reference = synthetic_profile(name, depth, seed + "fixed", other, fraction)
                actual = None if missing else reference.model_id
                base, extra = decisions(target, [reference, sibling, outside])
                group = "missing" if missing else "present"
                counts = totals.setdefault(group, Counter())
                counts["queries"] += 1
                counts["family_correct"] += base.family == target.family
                counts["family_wrong"] += base.family not in ("unknown", target.family)
                for label, result in (("default", base), ("recheck", extra)):
                    counts[label + "_correct"] += bool(actual and result.model_id == actual)
                    counts[label + "_wrong"] += (
                        result.model_id is not None and result.model_id != actual
                    )
                    counts[label + "_abstained"] += result.model_id is None
    return dict(depth=depth, **totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, help="Run unseen request labels instead of simulations"
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Include all non-primary labels and use the new language splits",
    )
    args = parser.parse_args()
    if args.expanded and not args.dataset:
        parser.error("--expanded requires --dataset")
    if args.dataset:
        languages = ("en-ar", "zh-ru") if args.expanded else ("en-ru", "ar-zh")
        results = [
            outside_registry(args.dataset, lang, limited=limited, expanded=args.expanded)
            for lang in languages
            for limited in (False, True)
        ]
        if args.expanded:
            results.extend(
                outside_registry(args.dataset, lang, limited=True, expanded=True)
                for lang in ("en-zh", "ar-ru")
            )
    else:
        results = [simulations(depth) for depth in ("quick", "standard", "deep")]
    print(json.dumps(results, indent=2))
