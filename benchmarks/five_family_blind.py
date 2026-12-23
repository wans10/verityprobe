"""Masked, standard-budget replay for a five-family reference library.

Tomáš Bruckner, Zenodo 21278557, CC BY 4.0. Request labels only.
No network, saved registry, raw outputs or commercial keys.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from verityprobe.models import FingerprintProfile
from verityprobe.stats import assess_identification, rank_candidate_models

if __package__:
    from .public_fingerprints import load_samples
else:
    from public_fingerprints import load_samples

FIVE = ("deepseek", "qwen", "kimi", "glm", "doubao")
SEED = 638821


def masked(profile):
    return FingerprintProfile(
        profile_id="held-out",
        model_id="unknown",
        family="unknown",
        display_name="unknown",
        provider="openai_compat",
        probe_pack_version=profile.probe_pack_version,
        single_token=profile.single_token,
    )


def evaluate(path, languages, seed=SEED):
    refs, targets, size = load_samples(path, languages, standard_seed=seed, split_seed=seed)
    bank = [p for p in refs if p.family in FIVE]
    # Choose by request labels only, before considering response quality.
    sample = {}
    for family in FIVE:
        options = sorted(p.model_id for p in bank if p.family == family)
        if not options:
            raise ValueError("Missing required family")
        rng = random.Random(f"{seed}:{family}")
        sample[family] = rng.sample(options, k=min(3, len(options)))
    summary = {}
    for name, limit in (("single", 1), ("two", 2), ("three", 3), ("full", None)):
        library = (
            bank if limit is None else [p for p in bank if p.model_id in sample[p.family][:limit]]
        )
        ids = {p.model_id for p in library}
        count = Counter()
        for target in targets:
            _, ranking = rank_candidate_models(masked(target), library)
            decision = assess_identification(ranking)
            if target.family not in FIVE:
                count["outside"] += 1
                count["outside_called"] += int(decision.family != "unknown")
                continue
            count["queries"] += 1
            count["called"] += int(decision.family != "unknown")
            count["correct"] += int(decision.family == target.family)
            count["id_called"] += int(decision.model_id is not None)
            count["id_correct"] += int(decision.model_id == target.model_id)
            if target.model_id not in ids:
                count["missing"] += 1
                count["missing_wrong_family"] += int(
                    decision.family not in ("unknown", target.family)
                )
            unseen = assess_identification([m for m in ranking if m.model_id != target.model_id])
            count["without_id_false_calls"] += int(unseen.model_id is not None)
            absent = assess_identification([m for m in ranking if m.family != target.family])
            count["without_family_false_calls"] += int(absent.family != "unknown")
        summary[name] = {"references": len(library), **count}
    return {
        "languages": languages,
        "seed": seed,
        "size": size,
        "sampled_labels": sample,
        **summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument("--seed", type=int, default=SEED)
    options = parser.parse_args()
    print(
        json.dumps(
            evaluate(options.dataset, options.languages, options.seed), indent=2, sort_keys=True
        )
    )
