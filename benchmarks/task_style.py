"""Choose stylometry by task on development pairs, then replay unseen Arena shards.

The caller supplies four local, pinned Parquet files. Only the development
shard is used for estimating feature weights, thresholds and method choices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from verityprobe.models import StylometryProfile
from verityprobe.probes.behavioral import extract_stylometry_features
from verityprobe.stats import compare_stylometry_profiles

if __package__:
    from . import arena_transfer as arena
    from . import writing_style as writing
else:
    import arena_transfer as arena
    import writing_style as writing

HASHES = (
    arena.SHA256,
    "0cd29a6e3261159f41a69b28cd7f08c0bbbc1ef08ba18438d386a1b0c144af8a",
    "c633264fe8f0fa26cc9aa49961a75dc428791f70c7a476cbed766963b88bee24",
    "5bcf04c9f4488006a4a7ee944d886ee123e118b7f7d2db04b4ff6dbd8125e6b0",
)
TASKS = ("zh", "en", "math", "code")
FIXED = ("current", "english", "multilingual", "layout", "pooled")
METHODS = (*FIXED, "specific")
SEEDS = range(5)


def classify(row):
    """Keep each pair in only one stratum, including on mixed-language tasks."""
    tags = arena.tags_for(row)
    for tag in ("code", "math", "zh"):
        if tag in tags:
            return [tag]
    return ["en"] if row["language"] == "en" else []


def partition(pairs):
    """Reserve one third of development prompts for estimating feature weights."""
    fit, calibration = [], []
    for pair in pairs:
        key = hashlib.sha256(b"fit/" + pair[0]).digest()
        (fit if int.from_bytes(key, "big") % 3 == 0 else calibration).append(pair)
    return fit, calibration


_LINE = tuple(
    re.compile(p, re.M)
    for p in (
        r"^[ \t]*#{1,6} ",
        r"^[ \t]*[-+*] ",
        r"^[ \t]*\d+[.)、] ",
        r"^[ \t]*\*\*",
        r"^\s*$",
        r"^[ \t]*>",
        r"^ {4}",
        r"^\t",
        r"^[ \t]*\|",
        r"^---+$",
        r"^[ \t]*```",
        r":$",
        r"：$",
        r"  $",
    )
)
_MARKS = (
    "**",
    "__",
    "`",
    "](http",
    " — ",
    "–",
    "→",
    "✅",
    "•",
    "【",
    "「",
    "\\(",
    "\\[",
    "\\boxed",
    "\\frac",
    "$$",
    " = ",
    " # ",
    "// ",
    "\n\n",
)


def layout(text):
    length = max(len(text), 1)
    rates = [len(p.findall(text)) for p in _LINE] + [text.count(x) for x in _MARKS]
    return np.sqrt(1000 * np.asarray(rates) / length)


def features(text):
    """Return observable rates only. Neither labels nor prompts enter the vector."""
    base = extract_stylometry_features({"response": text})
    return np.concatenate([list(base.values()), arena.multilingual(text), layout(text)])


def fit_weights(pairs):
    """Estimate repeatability, adjusting between-label variance for finite samples."""
    groups = defaultdict(list)
    for key, left, a, right, b in pairs:
        groups[left].append((key, a))
        groups[right].append((key, b))
    means, variances, noise = [], [], []
    for name in sorted(groups):
        if len(groups[name]) < 4:
            continue
        values = np.stack([features(t) for _, t in sorted(groups[name])[:64]])
        means.append(values.mean(axis=0))
        within = values.var(axis=0, ddof=1)
        variances.append(within)
        noise.append(within / len(values))
    if len(means) < 3:
        raise ValueError("Need at least three labels with four training replies each")
    between = np.maximum(0, np.var(means, axis=0, ddof=1) - np.mean(noise, axis=0))
    total = between + np.mean(variances, axis=0)
    # Weight stable dimensions more. Bound the influence of near-constant features.
    return np.sqrt(between) / (total + 0.001)


def matrices(pairs, weights, pooled):
    """All methods use the same prompts, candidates, sample sizes and order."""
    samples = defaultdict(list)
    cache = {}

    def encode(text):
        if text not in cache:
            cache[text] = np.concatenate([writing.marker_vector(text), features(text)])
        return cache[text]

    n_en = len(writing.WORDS.split()) + len(writing.PUNCTUATION)
    n_layout = len(_LINE) + len(_MARKS)
    n_multi = len(arena.multilingual(""))
    for seed in SEEDS:
        panel = arena.split(pairs, seed)
        names = sorted(panel)
        if len(names) < 3:
            raise ValueError("Need at least three labels for the missing-ID comparison")
        samples["current"].append(writing.current_distances(panel, names, range(6), "3", None))
        ref, query = [
            np.stack([np.mean([encode(panel[n][i, s]) for i in range(6)], axis=0) for n in names])
            for s in ("1", "3")
        ]
        for name, section in (
            ("english", slice(0, n_en)),
            ("multilingual", slice(-n_layout - n_multi, -n_layout)),
            ("layout", slice(-n_layout, None)),
        ):
            samples[name].append(writing.distances(query[:, section], ref[:, section]))
        for name, w in (("pooled", pooled), ("specific", weights)):
            samples[name].append(writing.distances(query[:, n_en:] * w, ref[:, n_en:] * w))
    return samples


def nearest(d, *, remove=False):
    """Return first distances and their ratios to the runner-up. Ties fail closed."""
    if d.ndim != 2 or d.shape[0] != d.shape[1] or len(d) < 3:
        raise ValueError("Expected a square matrix with at least three labels")
    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Invalid style distances")
    work = d.astype(float, copy=True)
    if remove:
        np.fill_diagonal(work, np.inf)
    first, second = np.partition(work, 1, axis=1)[:, :2].T
    ratio = np.divide(first, second, out=np.ones_like(first), where=second > 0)
    return first, ratio


@dataclass(frozen=True)
class Gate:
    limit: float
    ratio: float

    def accepts(self, distance, ratio):
        return (distance <= self.limit) & (ratio < self.ratio)


def calibrate(samples):
    """Target at most 5% false IDs on removed-label development trials only."""
    same = np.concatenate([d.diagonal() for d in samples])
    absent = np.concatenate([nearest(d, remove=True)[1] for d in samples])
    # Strict inequality excludes ties at the boundary, including two zero distances.
    return Gate(writing.cutoff(same), float(np.sort(absent)[len(absent) // 20]))


def score(samples, gate):
    counts = Counter()
    for d in samples:
        dist, ratio = nearest(d)
        correct = (dist == d.diagonal()) & (ratio < 1)
        accepted = gate.accepts(dist, ratio)
        absent = gate.accepts(*nearest(d, remove=True))
        counts.update(
            queries=len(d),
            top1=int(correct.sum()),
            correct=int((correct & accepted).sum()),
            wrong=int((~correct & accepted).sum()),
            abstain=int((~accepted).sum()),
            missing_id=int(absent.sum()),
        )
    return counts


def utility(counts):
    return (counts["correct"] - counts["wrong"] - counts["missing_id"]) / counts["queries"]


def select(counts):
    """Compare one global feature rule with a separate choice for each task."""
    fixed = max(FIXED, key=lambda m: sum(utility(counts[t][m]) for t in TASKS))
    chosen = {t: max(METHODS, key=lambda m, t=t: utility(counts[t][m])) for t in TASKS}
    return fixed, chosen


def develop(groups):
    parts = {t: partition(groups[t]) for t in TASKS}
    weights = {t: fit_weights(parts[t][0]) for t in TASKS}
    pooled = np.mean(list(weights.values()), axis=0)
    gates, counts = {}, {}
    for t in TASKS:
        samples = matrices(parts[t][1], weights[t], pooled)
        gates[t] = {m: calibrate(samples[m]) for m in METHODS}
        counts[t] = {m: score(samples[m], gates[t][m]) for m in METHODS}
    fixed, chosen = select(counts)
    info = {
        "fit_pairs": {t: len(parts[t][0]) for t in TASKS},
        "calibration_pairs": {t: len(parts[t][1]) for t in TASKS},
        "gates": {t: {m: vars(g) for m, g in rows.items()} for t, rows in gates.items()},
        "calibration": counts,
        "fixed": fixed,
        "selected": chosen,
    }
    return weights, pooled, gates, info


def evaluate(groups, weights, pooled, gates, info):
    results, sizes = {}, {}
    for task in TASKS:
        samples = matrices(groups[task], weights[task], pooled)
        sizes[task] = [len(d) for d in samples["current"]]
        row = {m: score(samples[m], gates[task][m]) for m in METHODS}
        row["fixed"] = row[info["fixed"]]
        row["selected"] = row[info["selected"][task]]
        results[task] = row
    return {"pairs": {t: len(groups[t]) for t in TASKS}, "candidates": sizes, "results": results}


def replacements(pairs, weights, gates):
    """Replace one answer with the other model's first reply to the very same prompt."""
    other = {}
    for _, left, a, right, b in pairs:
        if left == right or a == b or a in other or b in other:
            raise ValueError("Expected unique responses and distinct labels")
        other[a], other[b] = b, a

    totals = defaultdict(Counter)
    cache = {}

    def encoded(text):
        if text not in cache:
            cache[text] = features(text)
        return cache[text]

    def update(method, distances):
        # One baseline and six paired substitutions, not seven independent queries.
        baseline, *changed = [bool(x > gates[method].limit) for x in distances]
        totals[method].update(
            clean=1,
            clean_flags=int(baseline),
            trials=len(changed),
            flags=sum(changed),
            gained=sum(changed) if not baseline else 0,
            lost=len(changed) - sum(changed) if baseline else 0,
        )

    for seed in SEEDS:
        for row in arena.split(pairs, seed).values():
            reference = [row[i, "1"] for i in range(6)]
            original = [row[i, "3"] for i in range(6)]
            versions = [original] + [
                [other[t] if i == j else t for i, t in enumerate(original)] for j in range(6)
            ]
            base = style_profile(reference)
            update(
                "current",
                [compare_stylometry_profiles(style_profile(v), base)["distance"] for v in versions],
            )
            ref = np.mean([encoded(t) for t in reference], axis=0)
            queries = np.stack([np.mean([encoded(t) for t in v], axis=0) for v in versions])
            update("specific", np.linalg.norm((queries - ref) * weights, axis=1))
    return dict(totals)


def style_profile(texts):
    outputs = {str(i): t for i, t in enumerate(texts)}
    return StylometryProfile(features=extract_stylometry_features(outputs))


def run(paths):
    sessions, seen = set(), set()

    def read(i):
        return arena.collect(
            arena.records(paths[i], expected_hash=HASHES[i]),
            classify=classify,
            sessions=sessions,
            seen=seen,
        )

    counts, groups = read(0)
    trained = develop(groups)
    del groups
    report = {"sha256": HASHES, "development": {"coverage": counts, **trained[-1]}, "held_out": []}
    for i in (1, 2, 3):
        counts, groups = read(i)
        report["held_out"].append({"coverage": counts, **evaluate(groups, *trained)})
        if i == 3:
            weights, _, gates, _ = trained
            report["one_of_six"] = {
                task: replacements(groups[task], weights[task], gates[task]) for task in TASKS
            }
        del groups
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "shards", nargs=4, type=Path, help="Pinned Arena 140k shards 00000 through 00003 in order"
    )
    print(json.dumps(run(parser.parse_args().shards), indent=2, sort_keys=True))
