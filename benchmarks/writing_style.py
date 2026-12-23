"""Offline text-only style comparison on EQ-Bench Creative Writing v3.

Read the upstream archive locally. Do not execute responses, query an endpoint,
populate a registry, or emit text. Three iterations have different modifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from verityprobe.models import StylometryProfile
from verityprobe.probes.behavioral import extract_stylometry_features
from verityprobe.stats import compare_stylometry_profiles

SHA256 = "7e1f141f6ff00cb37acc0e2df6a73b8264c305a2f38c0c087c59a7b3ca4759ec"
MEMBER = "creative_bench_runs.json"
SLOTS = ("1", "2", "3")
PREFIXES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "moonshotai": "kimi",
    "thudm": "glm",
    "z-ai": "glm",
    "deepseek": "deepseek",
    "qwen": "qwen",
    "mistralai": "mistral",
    "meta-llama": "llama",
    "x-ai": "xai",
}


EXTRA = {"gemini", "gemma", "mistral", "llama", "xai"}


def family(label: str) -> str | None:
    label = label.lower()
    prefix, slash, _ = label.partition("/")
    if label.startswith(("google/gemini-", "gemini-")):
        return "gemini"
    if label.startswith("google/gemma-"):
        return "gemma"
    if slash:
        return PREFIXES.get(prefix)
    if prefix.startswith("gpt-") or prefix == "o3":
        return "openai"
    if prefix.startswith("claude-"):
        return "anthropic"
    if prefix.startswith("kimi-"):
        return "kimi"
    return None


def read_archive(path: Path) -> dict:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the pinned EQ-Bench creative_bench_runs.zip")
        stream.seek(0)
        with ZipFile(stream) as archive:
            return json.loads(archive.read(MEMBER))


def collect(data: dict) -> tuple[dict, dict]:
    """Use a complete rectangular panel with identical inputs within each slot."""
    texts = {}
    bases = defaultdict(set)
    modifiers = defaultdict(set)
    attempts = failures = 0
    for run in data.values():
        label = run["test_model"]
        if run["status"] != "completed" or not family(label):
            continue
        if label in texts:
            raise ValueError(f"Duplicate run for {label}")
        texts[label] = {}
        for slot in SLOTS:
            for key, task in run["creative_tasks"].get(slot, {}).items():
                pid = int(key)
                if (
                    key != str(pid)
                    or task["test_model"] != label
                    or task["prompt_id"] != key
                    or str(task["iteration_index"]) != slot
                    or not task["base_prompt"].strip()
                    or len(task["results_by_modifier"]) != 1
                    or (pid, slot) in texts[label]
                ):
                    raise ValueError("Invalid task or iteration metadata")
                ((modifier, result),) = task["results_by_modifier"].items()
                if not modifier.strip() or [modifier] != task["seed_modifiers"]:
                    raise ValueError("Inconsistent modifier")
                attempts += 1
                bases[pid].add(task["base_prompt"])
                modifiers[pid, slot].add(modifier)
                text = result.get("model_response")
                if (
                    task["status"] != "completed"
                    or task["error"]
                    or result.get("generation_failed") is not False
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    failures += 1
                    continue
                texts[label][pid, slot] = text.strip()

    changed, missing, kept = [], [], []
    for pid in sorted(bases):
        variants = [modifiers[pid, s] for s in SLOTS]
        if any((pid, s) not in rows for rows in texts.values() for s in SLOTS):
            missing.append(pid)
        if (
            len(bases[pid]) != 1
            or any(len(v) != 1 for v in variants)
            or len(set.union(*variants)) != len(SLOTS)
        ):
            changed.append(pid)
        if pid not in changed and pid not in missing:
            kept.append(pid)
    if not kept:
        raise ValueError("No complete common tasks")
    panel = {}
    seen = set()
    for name in sorted(texts):
        panel[name] = {}
        for key in product(kept, SLOTS):
            answer = texts[name][key]
            if answer in seen:
                raise ValueError("Repeated response in the retained panel")
            seen.add(answer)
            panel[name][key] = answer
    return panel, dict(
        runs=len(data),
        families=dict(Counter(map(family, panel))),
        attempts=attempts,
        failed=failures,
        changed=changed,
        incomplete=missing,
        prompts=kept,
        answers=len(seen),
    )


# Fixed before evaluating the third variant. No learned vocabulary, topic
# keywords, judge scores, model names, or provider metadata enter the vectors.
WORDS = """
a an the and but or if when as so than that which who this these those
he she it they we i you his her its their my your was were is are be
had have has did do not no would could can to of in for on at by with from into
"""
PUNCTUATION = (".", ",", "?", "!", ":", ";", "—", "...", "…", '"', "“", "’", "-", "(", "\n")


def marker_vector(text: str) -> np.ndarray:
    tokens = Counter(re.findall("[a-z]+", text.lower()))
    counts = [tokens[word] for word in WORDS.split()] + [text.count(ch) for ch in PUNCTUATION]
    return np.sqrt(np.array(counts, dtype=float) / max(1, tokens.total()))


def distances(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.linalg.norm(query[:, None, :] - reference[None, :, :], axis=-1)


def current_distances(panel, names, prompts, slot, cap):
    """Compare aggregate vectors directly to measure transfer across variations."""

    def vector(name, iteration):
        output = {str(p): panel[name][p, iteration][:cap] for p in prompts}
        return StylometryProfile(features=extract_stylometry_features(output))

    refs = [vector(name, "1") for name in names]
    queries = [vector(name, slot) for name in names]
    return np.array(
        [[compare_stylometry_profiles(query, ref)["distance"] for ref in refs] for query in queries]
    )


def folds(names):
    groups = defaultdict(list)
    for name in names:
        groups[family(name)].append(name)
    split = set()
    for group in groups.values():
        ordered = sorted(group, key=lambda s: hashlib.sha256(s.encode()).digest())
        split.update(ordered[::2])
    return sorted(split), sorted(set(names) - split)


def select_prompts(vectors, training, prompts):
    """Rank prompts with training labels only, using variants 1 and 2."""
    quality = {}
    for pid in prompts:
        ref, query = (np.stack([vectors[name][pid, s] for name in training]) for s in ("1", "2"))
        d = distances(query, ref)
        same = d.diagonal()[:, None]
        wins = (d > same).sum() + 0.5 * ((d == same).sum() - len(training))
        quality[pid] = float(wins / (len(training) * (len(training) - 1)))
    return sorted(prompts, key=lambda p: (-quality[p], p))[:6]


def cutoff(calibration):
    """95th empirical quantile of within-label distances, never fit on the test fold."""
    values = np.sort(calibration)
    return float(values[math.ceil(0.95 * len(values)) - 1])


def masks(names):
    classes = np.array([family(name) for name in names])
    same = np.eye(len(names), dtype=bool)
    related = classes[:, None] == classes[None, :]
    return {"same": same, "sibling": related & ~same, "other": ~related}


def choose(row, threshold):
    """Experimental abstention for ID ranking, distinct from the binary screen."""
    order = np.argsort(row)
    if len(order) < 2:
        return None
    first, second = order[:2]
    if row[first] <= threshold and row[first] < row[second] and row[first] <= 0.8 * row[second]:
        return int(first)
    return None


def summarize(d, names, threshold, by_family=None):
    result = Counter(queries=len(names), ties=0, family_correct=0, id_correct=0)
    groups = masks(names)
    for key, mask in groups.items():
        result[key] = int(mask.sum())
        result[key + "_alerts"] = int((d[mask] > threshold).sum())
    for i, name in enumerate(names):
        remaining = np.delete(d[i], i)
        result["other_id_within_cutoff"] += int(remaining.min() <= threshold)
        wrong = int(choose(remaining, threshold) is not None)
        outside = d[i, groups["other"][i]]
        result["wrong_if_family_removed"] += int(choose(outside, threshold) is not None)
        pick = choose(d[i], threshold)
        result["accepted"] += int(pick is not None)
        result["accepted_correct"] += int(pick == i)
        nearest = np.flatnonzero(d[i] == d[i].min())
        best = names[nearest[0]] if len(nearest) == 1 else None
        result["ties"] += int(best is None)
        counts = dict(
            id_correct=int(name == best),
            family_correct=int(best is not None and family(name) == family(best)),
            wrong_if_id_removed=wrong,
        )
        result.update(counts)
        if by_family is not None:
            by_family[family(name)].update(queries=1, **counts)
    return result


def mixed_scores(reference, query, threshold, calibration):
    """Replace one answer at a time, keeping the prompt and modifier fixed."""
    # Compare the aggregate change against the largest per-task change.
    # Both scale and cutoff come from calibration labels only.
    scale = np.maximum(1e-8, np.median(calibration, axis=0))
    maxima = (calibration / scale).max(axis=1)
    limit = cutoff(maxima)
    shift = query - reference
    per_task = np.linalg.norm(shift, axis=2) / scale
    gap = shift.mean(axis=1)
    clean = {
        "mean": np.linalg.norm(gap, axis=1) > threshold,
        "peak": per_task.max(axis=1) > limit,
    }
    n = query.shape[1]
    totals = defaultdict(Counter)
    mask = ~np.eye(len(reference), dtype=bool)
    for pos in range(n):
        delta = (query[None, :, pos] - query[:, None, pos]) / n
        replace = distances(reference[:, pos], query[:, pos]) / scale[pos]
        rest = np.delete(per_task, pos, axis=1).max(axis=1)
        flags = {
            "mean": np.linalg.norm(gap[:, None, :] + delta, axis=2) > threshold,
            "peak": np.maximum(rest[:, None], replace) > limit,
        }
        for key, alerts in flags.items():
            original = clean[key][:, None]
            totals[key].update(
                mixtures=int(mask.sum()),
                alerts=int(alerts[mask].sum()),
                clean_alerts=int((mask & original).sum()),
                new_alerts=int((mask & alerts & ~original).sum()),
                lost_alerts=int((mask & ~alerts & original).sum()),
            )
    for key, counts in totals.items():
        counts["clean_queries"] = len(reference)
        counts["clean_alarms"] = int(clean[key].sum())
    return totals


def evaluate(panel, prompts, splits, cap=None):
    if len(set(prompts)) < 12 or len(set(prompts)) != len(prompts):
        raise ValueError("Need at least 12 shared tasks for disjoint six-task panels")
    vectors = {
        name: {key: marker_vector(text[:cap]) for key, text in row.items()}
        for name, row in panel.items()
    }
    results = defaultdict(Counter)
    plans = []
    by_family = defaultdict(Counter)

    def matrix(names, ids, slot):
        return np.array([[vectors[name][pid, slot] for pid in ids] for name in names])

    for train, test in splits:
        if (
            set(train) & set(test)
            or min(len(train), len(test)) < 3
            or len(set(train)) != len(train)
            or len(set(test)) != len(test)
        ):
            raise ValueError("Expected disjoint groups with at least three labels each")
        chosen = select_prompts(vectors, train, prompts)
        plan = {"training": len(train), "testing": len(test), "selected": chosen, "thresholds": {}}
        plans.append(plan)
        for key, ref_ids, query_ids in (
            ("six", prompts[:6], prompts[:6]),
            ("selected", chosen, chosen),
            ("all", prompts, prompts),
            ("unseen", prompts[:6], prompts[6:12]),
        ):
            train_query = matrix(train, query_ids, "2")
            train_ref = matrix(train, ref_ids, "1")
            cal = np.linalg.norm(train_query.mean(axis=1) - train_ref.mean(axis=1), axis=1)
            reference = matrix(test, ref_ids, "1")
            query = matrix(test, query_ids, "3")
            d = distances(query.mean(axis=1), reference.mean(axis=1))
            threshold = cutoff(cal)
            plan["thresholds"][key] = round(threshold, 8)
            breakdown = by_family if key == "selected" else None
            results[key].update(summarize(d, test, threshold, breakdown))
            if key in {"six", "selected"}:
                train_gaps = np.linalg.norm(train_query - train_ref, axis=2)
                for method, counts in mixed_scores(reference, query, threshold, train_gaps).items():
                    results[f"{key}_mix_{method}"].update(counts)
            if key == "six":
                old_cal = current_distances(panel, train, ref_ids, "2", cap)
                old_limit = cutoff(old_cal.diagonal())
                old = current_distances(panel, test, ref_ids, "3", cap)
                results["current"].update(summarize(old, test, old_limit))
                plan["thresholds"]["current"] = round(old_limit, 8)
                for group, mask in masks(test).items():
                    # The live style layer warns below 70% and flags below 45%.
                    results["current"][group + "_below_70"] += int((old[mask] > 0.30).sum())
                    results["current"][group + "_below_45"] += int((old[mask] > 0.55).sum())
    return dict(plans=plans, results=dict(results), selected_by_family=dict(by_family))


def run(path):
    panel, info = collect(read_archive(path))
    main = sorted(name for name in panel if family(name) not in EXTRA)
    other = sorted(set(panel) - set(main))
    left, right = folds(main)
    splits = [(left, right), (right, left)]
    return {
        "archive_sha256": SHA256,
        "coverage": info,
        "full": evaluate(panel, info["prompts"], splits),
        "prefix_600": evaluate(panel, info["prompts"], splits, cap=600),
        "transfer": evaluate(panel, info["prompts"], [(main, other)]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2, sort_keys=True))
