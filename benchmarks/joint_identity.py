"""Offline agreement between public short-answer and writing labels.

Both corpora name API requests. An exact spelling does not prove that the
providers, revisions, or even the underlying models match across collections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile, is_zipfile

import numpy as np

from verityprobe.models import StylometryProfile
from verityprobe.probes.behavioral import extract_stylometry_features
from verityprobe.stats import assess_identification, rank_candidate_models

if __package__:
    from . import public_fingerprints as short
    from . import writing_style as writing
else:
    import public_fingerprints as short
    import writing_style as writing

SHORT_SHA256 = "627c00076090f70db2feb154c88eb31eabf804dbbb100e249c2281dfaae5d237"
METHODS = ("short", "covered", "confirm", "joint")


def verify_short(path):
    if is_zipfile(path):
        with ZipFile(path) as archive, archive.open(short.MEMBER) as f:
            digest = hashlib.file_digest(f, "sha256")
    else:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256")
    if digest.hexdigest() != SHORT_SHA256:
        raise ValueError("Expected the pinned Zenodo 21278557 normalized.jsonl")


def align(profiles, panel):
    labels = {p.model_id: p.family for p in profiles}
    if len(labels) != len(profiles):
        raise ValueError("Ambiguous short-answer labels")
    common = {}
    for label in sorted(labels.keys() & panel.keys()):
        # The short-answer corpus groups both Gemma and Gemini under Google.
        group = writing.family(label)
        if labels[label] != ("google" if group in {"gemma", "gemini"} else group):
            raise ValueError("Inconsistent family labels")
        common[label] = labels[label]
    if len(common) < 3 or len(panel) == len(common):
        raise ValueError("Need shared labels and a separate writing calibration cohort")
    return common


def style_scores(panel, prompts, shared, cap=None, change_topic=False):
    """Fit a fixed six-prompt distance cutoff on writing-only labels."""
    calibration = sorted(panel.keys() - shared.keys())
    if len(prompts) < 12 or not calibration:
        raise ValueError("Insufficient writing controls")
    query_ids = prompts[6:12] if change_topic else prompts[:6]

    def vector(label, slot):
        ids = prompts[:6] if slot == "1" else query_ids
        return np.mean([writing.marker_vector(panel[label][p, slot][:cap]) for p in ids], axis=0)

    limit = writing.cutoff([np.linalg.norm(vector(k, "1") - vector(k, "2")) for k in calibration])
    refs = np.stack([vector(k, "1") for k in shared])
    queries = np.stack([vector(k, "3") for k in shared])
    return limit, {
        label: dict(zip(shared, map(float, row), strict=True))
        for label, row in zip(shared, writing.distances(queries, refs), strict=True)
    }


def identify(decision, leader, distances, limit):
    """Require agreement. Only the existing short-answer leader can be confirmed."""
    baseline = decision.model_id
    if baseline is None and decision.reason != "narrow_model_margin":
        return dict.fromkeys(METHODS)
    if baseline is not None and baseline != leader:
        raise ValueError("Short-answer ID is not the leader")
    ordered = sorted(distances, key=distances.get)
    supported = (
        len(ordered) >= 2
        and ordered[0] == leader
        and distances[leader] <= limit
        and distances[leader] < distances[ordered[1]]
    )
    confirmed = baseline if supported else None
    added = (
        supported
        and decision.reason == "narrow_model_margin"
        and (decision.model_margin or 0) > 0
        and distances[leader] <= 0.8 * distances[ordered[1]]
    )
    return {
        "short": baseline,
        "covered": baseline if baseline in distances else None,
        "confirm": confirmed,
        "joint": leader if added else confirmed,
    }


def rankings(refs, queries, shared):
    """Include every short-answer reference, even when its style is unknown."""
    for q in queries:
        if q.model_id not in shared:
            continue
        blind = q.model_copy(
            update={
                "profile_id": "held-out",
                "model_id": "unknown",
                "display_name": "",
                "family": "unknown",
            }
        )
        _, ranked = rank_candidate_models(blind, refs)
        yield q.model_id, [m for m in ranked if m.sufficient_data]


def existing_scores(refs, queries, shared, panel, prompts):
    """Run the application's own layer weighting, including missing style references."""

    def attach(profile, slot):
        if profile.model_id not in shared:
            return profile
        texts = {str(p): panel[profile.model_id][p, slot] for p in prompts[:6]}
        style = StylometryProfile(features=extract_stylometry_features(texts))
        return profile.model_copy(update={"stylometry": style})

    weighted = rankings([attach(p, "1") for p in refs], [attach(p, "3") for p in queries], shared)
    totals = Counter()
    for truth, matches in weighted:
        chosen = assess_identification(matches).model_id
        absent = assess_identification([m for m in matches if m.model_id != truth])
        outside = assess_identification([m for m in matches if m.family != shared[truth]])
        totals.update(
            correct=int(chosen == truth),
            wrong=int(chosen is not None and chosen != truth),
            abstained=int(chosen is None),
            missing_id=int(absent.model_id is not None),
            missing_family=int(outside.model_id is not None),
        )
    return totals


def compare(ranked, shared, limit, writing_rows):
    totals = {method: Counter() for method in METHODS}
    changes = defaultdict(list)
    comparable = 0
    if (
        ranked.keys() != shared.keys()
        or writing_rows.keys() != shared.keys()
        or any(row.keys() != shared.keys() for row in writing_rows.values())
    ):
        raise ValueError("Incomplete query panel")
    for truth, matches in ranked.items():
        comparable += int(any(m.model_id == truth for m in matches))
        for scenario in ("full", "missing_id", "missing_family"):
            # Remove the label from BOTH sources before making either decision.
            # Family removal also drops short-only alternatives in that family.
            candidates = matches
            distances = writing_rows[truth]
            if scenario == "missing_id":
                candidates = [m for m in matches if m.model_id != truth]
                distances = {k: v for k, v in distances.items() if k != truth}
            elif scenario == "missing_family":
                candidates = [m for m in matches if m.family != shared[truth]]
                distances = {k: v for k, v in distances.items() if shared[k] != shared[truth]}
            decision = assess_identification(candidates)
            leader = candidates[0].model_id if candidates else None
            picks = identify(decision, leader, distances, limit)
            for method, selected in picks.items():
                if scenario == "full":
                    totals[method]["correct"] += int(selected == truth)
                    totals[method]["wrong"] += int(selected is not None and selected != truth)
                    totals[method]["abstained"] += int(selected is None)
                else:
                    totals[method][scenario] += int(selected is not None)
            if len(set(picks.values())) > 1:
                changes[scenario].append(dict(requested=truth, **picks))
            if scenario != "full":
                continue
            # Force disagreement between the two sources. Even a correct
            # short-answer ID would not describe all of these responses.
            for donor, row in writing_rows.items():
                if donor == truth:
                    continue
                key = "sibling_mix" if shared[donor] == shared[truth] else "other_mix"
                for method, candidate in identify(decision, leader, row, limit).items():
                    totals[method][key] += int(candidate is not None)
    n = len(shared)
    siblings = sum(size * (size - 1) for size in Counter(shared.values()).values())
    return {
        "queries": n,
        "comparable": comparable,
        "cutoff": round(limit, 8),
        "sibling_mix": siblings,
        "other_mix": n * (n - 1) - siblings,
        "results": totals,
        "changed": dict(changes),
    }


def evaluate(short_path, writing_path, languages="en-zh", standard_seed=None, swap=False):
    verify_short(short_path)
    panel, info = writing.collect(writing.read_archive(writing_path))
    refs, queries, size = short.load_samples(
        short_path,
        languages,
        families=short.FAMILIES | short.EXTRA_FAMILIES,
        standard_seed=standard_seed,
    )
    if swap:
        refs, queries = queries, refs
    shared = align(refs, panel)
    ranking = dict(rankings(refs, queries, shared))

    controls = {}
    for name, cap, different in (
        ("full", None, False),
        ("prefix_600", 600, False),
        ("unseen", None, True),
    ):
        limit, rows = style_scores(panel, info["prompts"], shared, cap, different)
        controls[name] = compare(ranking, shared, limit, rows)
        if name == "full":
            paired = {
                q: [m for m in matches if m.model_id in shared] for q, matches in ranking.items()
            }
            controls["paired_only"] = compare(paired, shared, limit, rows)
    return {
        "short": size,
        "writing": len(panel),
        "calibration": len(panel) - len(shared),
        "families": dict(Counter(shared.values())),
        "shared_labels": list(shared),
        "languages": languages,
        "standard_seed": standard_seed,
        "swap": swap,
        "controls": controls,
        "existing": existing_scores(refs, queries, shared, panel, info["prompts"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("short_path", type=Path)
    parser.add_argument("writing_path", type=Path)
    parser.add_argument("--languages", choices=("en-zh", "ar-ru"), default="en-zh")
    parser.add_argument("--standard-seed", type=int)
    parser.add_argument("--swap", action="store_true", help="Exchange the short-answer halves")
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, sort_keys=True))
