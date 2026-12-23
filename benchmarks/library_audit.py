"""Check whether library warnings repeat on separate replies for the same label.

Bruckner, Zenodo 21278557, CC BY 4.0. No live calls or writes to the registry.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from verityprobe.library_audit import audit_library
from verityprobe.stats import assess_identification, rank_candidate_models

if __package__:
    from .five_family_blind import FIVE, masked
    from .public_fingerprints import load_samples
else:
    from five_family_blind import FIVE, masked
    from public_fingerprints import load_samples


def evaluate(path, languages, seed):
    refs, targets, _ = load_samples(path, languages, standard_seed=seed, split_seed=seed)
    bank = [p for p in refs if p.family in FIVE]
    report = audit_library(bank, pack=bank[0].probe_pack_version)
    rows = {r["model_id"]: r for r in report["rows"]}
    counts = Counter()
    ids = []
    for query in targets:
        if query.family not in FIVE:
            continue
        row = rows[query.model_id]
        counts["queries"] += 1
        # Reference-side diagnostics and query-side observations share only
        # the competing library. No target responses enter the precheck.
        for field in ("without_id", "without_family"):
            hide_family = field == "without_family"
            candidates = [
                p
                for p in bank
                if p.model_id != query.model_id and (not hide_family or p.family != query.family)
            ]
            _, ranking = rank_candidate_models(masked(query), candidates)
            d = assess_identification(ranking)
            if hide_family:
                warned = row[field].get("called_family", "unknown")
                observed = d.family
                empty = "unknown"
            else:
                warned = row[field].get("called_id")
                observed = d.model_id
                empty = None
                if observed is not None:
                    ids.append({"hidden": query.model_id, "assigned": observed, "warned": warned})
            counts[field + "_warned"] += int(warned != empty)
            counts[field + "_observed"] += int(observed != empty)
            counts[field + "_repeated"] += int(warned != empty and warned == observed)
            counts[field + "_insufficient"] += int(row[field]["status"] == "insufficient")
    return {"languages": languages, "seed": seed, "counts": dict(counts), "false_ids": ids}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--languages", choices=("en-zh", "ar-ru", "en-ar", "zh-ru"), default="en-zh"
    )
    parser.add_argument("--seed", type=int, default=638821)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, args.languages, args.seed), indent=2, sort_keys=True))
