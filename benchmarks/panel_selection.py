"""Paired test of question selection on disjoint request labels, without usage."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from verityprobe.models import SingleTokenDistribution
from verityprobe.routing import family_counts, routing_test
from verityprobe.stats import compare_single_token_profiles, compute_api_tail_audit

if __package__:
    from .mixed_routing import PAIRS, summarize, verdict
    from .public_fingerprints import FAMILIES, load_samples
    from .selection import choose_panel, panel_scores
else:
    from mixed_routing import PAIRS, summarize, verdict
    from public_fingerprints import FAMILIES, load_samples
    from selection import choose_panel, panel_scores

UNSEEN = {"google": "google", "mistralai": "mistral", "meta-llama": "llama", "x-ai": "xai"}
UNSEEN_PAIRS = (("google", "mistral"), ("llama", "xai"))
RATES = (0, 5, 10, 15, 25, 50, 100)
REPEATS = 10


def draw(profile, key, seed):
    d = profile.single_token[key]
    values = sorted(Counter(d.counts).elements())
    # Preserve missing attempts. Neither the tested label nor the substitute
    # gets to veto questions on the basis of answer availability.
    values.extend([""] * (d.total_trials - len(values)))
    return random.Random(f"{seed}:{profile.profile_id}:{key}").sample(values, REPEATS)


def distribution(key, answers):
    counts = Counter(a for a in answers if a)
    return SingleTokenDistribution(
        probe_id=key,
        counts=dict(counts),
        total_trials=len(answers),
        error_count=len(answers) - counts.total(),
    )


def compare(base, batch, bank):
    short = compare_single_token_profiles(batch, base)
    tail = {}
    if short["sufficient_data"]:
        short["routing"] = routing_test(batch, base, bank)
        tail = compute_api_tail_audit(batch, base)
    return verdict(short, tail)


def trials(refs, targets, pairs, seed, rates):
    by_id = {r.model_id: r for r in refs}
    for claimed, other in pairs:
        for target in (t for t in targets if t.family == claimed):
            ref = by_id[target.model_id]
            bank = family_counts(ref, refs)
            scores = panel_scores(
                refs,
                family=claimed,
                claimed_id=target.model_id,
                pack=ref.probe_pack_version,
                simulated=False,
                settings=ref.sampling_settings,
            )
            languages = {k: k.rsplit(".", 1)[1] for k in ref.single_token}
            rng = random.Random(f"{seed}:{target.model_id}")
            default = []
            for language in sorted(set(languages.values())):
                default.extend(
                    rng.sample(sorted(k for k, v in languages.items() if v == language), 9)
                )
            planned = choose_panel(default, scores, languages)
            keys = sorted(set(default) | set(planned))
            base = {k: distribution(k, draw(ref, k, seed)) for k in keys}
            genuine = {k: draw(target, k, seed) for k in keys}
            for alt in [None, *(p for p in targets if p.family == other)]:
                alt_id = alt.model_id if alt else None
                substitute = {k: draw(alt, k, seed) for k in keys} if alt else genuine
                routes = random.Random(f"{seed}:{target.model_id}:{alt_id}")
                uniforms = [[routes.random() for _ in range(REPEATS)] for _ in default]
                for rate in rates:
                    if (rate == 0) != (alt is None):
                        continue
                    # Couple route assignments by slot across equal-budget panels.
                    mask = [[u < rate / 100 for u in row] for row in uniforms]
                    results = {}
                    for mode, panel in (("default", default), ("selected", planned)):
                        batch = {
                            k: distribution(
                                k,
                                [
                                    substitute[k][j] if flag else genuine[k][j]
                                    for j, flag in enumerate(mask[i])
                                ],
                            )
                            for i, k in enumerate(panel)
                        }
                        results[mode] = compare({k: base[k] for k in panel}, batch, bank)
                    yield dict(
                        declared=target.model_id,
                        alternative=alt_id,
                        rate=rate,
                        replaced=sum(map(sum, mask)),
                        verdicts=results,
                        default=default,
                        selected=planned,
                    )


def evaluate(dataset, languages, seed, cohort, rates):
    families, pairs = (UNSEEN, UNSEEN_PAIRS) if cohort == "holdout" else (FAMILIES, PAIRS)
    refs, targets, size = load_samples(dataset, languages, families=families)
    cases = list(trials(refs, targets, pairs, seed, rates))
    if not cases:
        raise ValueError("No matching labels in this cohort")
    return dict(
        source="Tomáš Bruckner, Zenodo 21278557, CC BY 4.0, OpenRouter labels",
        languages=languages,
        cohort=cohort,
        seed=seed,
        sample=size,
        calls_per_side=18 * REPEATS,
        summary=summarize(cases),
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument("--cohort", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--seed", type=int, default=112358)
    parser.add_argument("--rates", type=int, choices=RATES, nargs="+", default=RATES)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.dataset, args.languages, args.seed, args.cohort, sorted(set(args.rates))),
            indent=2,
        )
    )
