"""Offline benchmark on Bruckner's CC BY 4.0 Zenodo record 21278557.

Use the downloaded ZIP or its data/derived/normalized.jsonl. These are
OpenRouter request labels. Never put them in a trusted VerityProbe registry.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from zipfile import ZipFile, is_zipfile

from verityprobe.models import FingerprintProfile, ModelFamily, SingleTokenDistribution
from verityprobe.stats import assess_identification, rank_candidate_models

FAMILIES: dict[str, ModelFamily] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "deepseek": "deepseek",
    "qwen": "qwen",
    "moonshotai": "kimi",
    "z-ai": "glm",
    "bytedance-seed": "doubao",  # Seed grouping only, not an Ark deployment verification
}
EXTRA_FAMILIES: dict[str, ModelFamily] = {
    "google": "google",
    "mistralai": "mistral",
    "meta-llama": "llama",
    "x-ai": "xai",
}
MEMBER = "data/derived/normalized.jsonl"


def records(path: Path) -> Iterator[dict]:
    if is_zipfile(path):
        with ZipFile(path) as archive, archive.open(MEMBER) as rows:
            for line in rows:
                yield json.loads(line)
    else:
        with path.open("rb") as rows:
            for line in rows:
                yield json.loads(line)


def load_samples(
    path: Path,
    languages: str,
    *,
    families: dict[str, ModelFamily] | None = None,
    standard_seed: int | None = None,
    split_seed: int | None = None,
) -> tuple[list[FingerprintProfile], list[FingerprintProfile], dict]:
    families = FAMILIES if families is None else families
    counts = defaultdict(Counter)
    models = {}
    probes = set()
    seen = set()
    accepted = 0
    positions: dict[str, list[int]] = {}
    for row in records(path):
        model = row["model"]
        family = families.get(model.partition("/")[0])
        if (
            not family
            or row["run_id"] != "main-02"
            or row["temperature"] != 1
            or row["lang"] not in languages.split("-")
            or row["task_id"] == "secret-password"
            or not 0 <= row["rep"] < 30
        ):
            continue
        probe = row["task_id"] + "." + row["lang"]
        # Keep even labels whose selected attempts are entirely absent.
        models[model] = family
        probes.add(probe)
        # Assign all 30 possible repetitions before considering whether each
        # answer exists or is valid. Missing attempts keep their assigned slot.
        rep = row["rep"]
        if split_seed is not None:
            if probe not in positions:
                slots = list(range(30))
                random.Random(f"{split_seed}:{probe}").shuffle(slots)
                positions[probe] = slots
            rep = positions[probe][rep]
        if standard_seed is not None and rep % 15 >= 10:
            continue
        key = model, probe, row["rep"]
        if key in seen:
            raise ValueError(f"Repeated observation {key}")
        seen.add(key)
        if row["answer_class"] == "valid" and row["normalized"]:
            counts[model, probe, rep // 15][row["normalized"]] += 1
            accepted += 1
    repeats = 15
    if standard_seed is not None:
        # Draw a fixed bilingual panel from task names only, before filtering
        # invalid answers. The two halves use slots 0-9 and 15-24.
        repeats = 10
        rng = random.Random(standard_seed)
        probes = {
            key
            for lang in languages.split("-")
            for key in rng.sample(sorted(k for k in probes if k.endswith("." + lang)), 9)
        }
        seen = {key for key in seen if key[1] in probes}
        accepted = sum(c.total() for (_, key, _), c in counts.items() if key in probes)

    if not accepted:
        raise ValueError("Expected main-02 normalized answers at temperature 1")

    def build(split: int) -> list[FingerprintProfile]:
        profiles = []
        for model, family in sorted(models.items()):
            distributions = {}
            for probe in sorted(probes):
                answers = counts[model, probe, split]
                distributions[probe] = SingleTokenDistribution(
                    probe_id=probe,
                    counts=dict(answers),
                    total_trials=repeats,
                    error_count=repeats - sum(answers.values()),
                )
            profiles.append(
                FingerprintProfile(
                    profile_id=f"split-{split}/{model}",
                    model_id=model,
                    family=family,
                    provider="openai_compat",
                    display_name=model,
                    probe_pack_version=f"zenodo-21278557-main-02-{languages}",
                    single_token=distributions,
                )
            )
        return profiles

    return (
        build(0),
        build(1),
        {
            "models": len(models),
            "prompts": len(probes),
            "rows": len(seen),
            "valid": accepted,
        },
    )


def evaluate(
    path: Path,
    languages: str = "en-zh",
    *,
    extra=False,
    swap=False,
    standard_seed=None,
    split_seed=None,
    recheck_siblings=False,
) -> dict:
    refs, targets, size = load_samples(
        path,
        languages,
        families=EXTRA_FAMILIES if extra else FAMILIES,
        standard_seed=standard_seed,
        split_seed=split_seed,
    )
    if swap:
        refs, targets = targets, refs
    results = []
    comparisons = defaultdict(Counter)
    summary = Counter()
    for idx, target in enumerate(targets):
        # Hide the requested label. Only distributions are available in this dataset.
        blind = target.model_copy(
            update={
                "profile_id": "held-out",
                "model_id": "unknown",
                "family": "unknown",
                "display_name": "unknown",
            }
        )
        _, ranking = rank_candidate_models(blind, refs)
        usable = [m for m in ranking if m.sufficient_data]
        by_id = {m.model_id: m for m in usable}
        for ref in refs:
            group = (
                "same_id"
                if ref.model_id == target.model_id
                else "sibling"
                if ref.family == target.family
                else "different_family"
            )
            match = by_id.get(ref.model_id)
            status = "unscored" if not match else "consistent" if match.compatible else "divergent"
            comparisons[group][status] += 1

        options = {"recheck_siblings": True} if recheck_siblings else {}
        decision = assess_identification(usable, **options)
        unseen_id = assess_identification(
            [m for m in usable if m.model_id != target.model_id], **options
        )
        unseen_family = assess_identification(
            [m for m in usable if m.family != target.family], **options
        )
        summary["queries"] += 1
        summary["same_id_comparable"] += int(target.model_id in by_id)
        summary["top1_id_correct"] += int(bool(usable) and usable[0].model_id == target.model_id)
        summary["top1_family_correct"] += int(bool(usable) and usable[0].family == target.family)
        summary["family_called"] += int(decision.family != "unknown")
        summary["family_correct"] += int(decision.family == target.family)
        summary["id_called"] += int(decision.model_id is not None)
        summary["id_correct"] += int(decision.model_id == target.model_id)
        summary["withheld_id_false_calls"] += int(unseen_id.model_id is not None)
        summary["withheld_id_family_correct"] += int(unseen_id.family == target.family)
        summary["withheld_id_family_wrong"] += int(
            unseen_id.family not in ("unknown", target.family)
        )
        summary["withheld_family_false_calls"] += int(unseen_family.family != "unknown")
        results.append(
            {
                "requested": target.model_id,
                "family": target.family,
                "top": usable[0].model_id if usable else None,
                "classified_family": decision.family,
                "classified_id": decision.model_id,
                "reason": decision.reason,
                "model_margin": decision.model_margin,
                "without_id": unseen_id.model_id,
                "without_id_reason": unseen_id.reason,
                "without_id_family": unseen_id.family,
                "without_id_margin": unseen_id.model_margin,
                "without_family": unseen_family.family,
                "without_family_id": unseen_family.model_id,
                "without_family_reason": unseen_family.reason,
            }
        )
        if (idx + 1) % 10 == 0:
            print(
                f"Compared {idx + 1}/{len(targets)} held-out profiles", file=sys.stderr, flush=True
            )

    return {
        "source": "Bruckner, Zenodo 21278557, CC BY 4.0, OpenRouter labels",
        "languages": languages,
        "sample": size,
        "extra_families": extra,
        "swapped": swap,
        "standard_seed": standard_seed,
        "split_seed": split_seed,
        "recheck_siblings": recheck_siblings,
        "short_answer_pairs": dict(comparisons),
        "summary": dict(summary),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", type=Path, help="Local pamela-publish-data.zip or normalized.jsonl"
    )
    parser.add_argument(
        "--languages",
        choices=("en-zh", "ar-ru", "en-ru", "ar-zh", "en-ar", "zh-ru"),
        default="en-zh",
    )
    parser.add_argument("--extra", action="store_true", help="Use the separate four-family cohort")
    parser.add_argument("--swap", action="store_true", help="Exchange reference and query halves")
    parser.add_argument(
        "--standard-seed", type=int, help="Sample 9 tasks per language, 10 attempts each"
    )
    parser.add_argument(
        "--split-seed", type=int, help="Shuffle repetition slots per prompt before splitting"
    )
    parser.add_argument(
        "--recheck-siblings", action="store_true", help="Use the experimental sibling contrast"
    )
    args = parser.parse_args()
    result = evaluate(
        args.dataset,
        args.languages,
        extra=args.extra,
        swap=args.swap,
        standard_seed=args.standard_seed,
        split_seed=args.split_seed,
        recheck_siblings=args.recheck_siblings,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
