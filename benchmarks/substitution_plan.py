"""Enumerate directed substitution controls from the bundled signed release, offline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

from verityprobe.enrollment_plan import parse_plan
from verityprobe.library import decode_release
from verityprobe.updates import CURRENT_BUNDLE

PRIORITY_FILE = Path(__file__).resolve().parents[1] / "examples" / "p0-models.json"

# Experimental tier assignments, not inferred from price, model names or output length.
# Each pair is (advertised, routed). Require explicit same-tier versions for version tests.
DOWNGRADES = (
    ("gpt-6.3-astra", "gpt-6-luna"),
    ("claude-opus-5-6", "claude-haiku-5-5"),
    ("gemini-4-carbon", "gemini-4-hydrogen"),
)
VERSIONS = (
    ("claude-sonnet-5-6", "claude-sonnet-5-5"),
    ("claude-opus-5-6", "claude-opus-5-5"),
)
P0 = ("cross_provider", "downgrade", "version_swap")


def plan(providers: dict[str, str], *, downgrades=DOWNGRADES, versions=None) -> dict:
    """Never treat a different model ID or collection date as proof of a version change."""
    if versions is None:
        versions = tuple(
            (a, b) for a, b in VERSIONS if providers.get(a) == providers.get(b) == "anthropic"
        )
    labels = {}
    for pairs, kind, reverse in (
        (downgrades, "downgrade", "reverse_control"),
        (versions, "version_swap", "version_swap"),
    ):
        for a, b in pairs:
            if a not in providers or b not in providers:
                continue
            if a == b or providers[a] != providers[b] or (a, b) in labels:
                raise ValueError("Conflicting or invalid same-provider pair")
            labels[a, b] = kind
            labels[b, a] = reverse

    cases = []
    for a, b in product(sorted(providers), repeat=2):
        if a == b:
            kind = "same_model"
        elif providers[a] != providers[b]:
            kind = "cross_provider"
        else:
            kind = labels.get((a, b), "unclassified")
        cases.append({"claimed": a, "routed": b, "scenario": kind})
    counts = Counter(row["scenario"] for row in cases)
    return {
        "p0": {key: counts[key] for key in P0},
        "controls": {key: counts[key] for key in ("same_model", "reverse_control")},
        "unclassified": counts["unclassified"],
        "cases": cases,
    }


def bundled_plan() -> dict:
    release = decode_release(CURRENT_BUNDLE.read_bytes())
    providers = {p.model_id: p.provider for p in release.profiles}
    if len(providers) != len(release.profiles):
        raise ValueError("Ambiguous model IDs")
    return {"library_version": release.version, **plan(providers)}


def priority_plan() -> dict:
    """Compare the target list with the bundled snapshot without claiming API availability."""
    targets = parse_plan(PRIORITY_FILE.read_bytes())
    release = decode_release(CURRENT_BUNDLE.read_bytes())
    signed = {(p.provider, p.model_id, p.depth) for p in release.profiles}
    providers = {}
    inventory = []
    for item in targets.models:
        if item.model in providers or item.depth != "standard":
            raise ValueError("Priority models require unique IDs and standard depth")
        providers[item.model] = item.provider
        inventory.append(
            {
                "provider": item.provider,
                "model": item.model,
                "in_bundle": (item.provider, item.model, item.depth) in signed,
            }
        )

    result = plan(providers)
    missing = [m["model"] for m in inventory if not m["in_bundle"]]
    for case in result["cases"]:
        case["missing_references"] = [
            name for name in dict.fromkeys((case["claimed"], case["routed"])) if name in missing
        ]
    return {
        "library_version": release.version,
        "models": inventory,
        "missing_models": missing,
        "cases_with_both_references": sum(not c["missing_references"] for c in result["cases"]),
        **result,
    }


def version_plan() -> dict:
    """Inventory only the registered pairs. No aliases, provider calls or private samples."""
    release = decode_release(CURRENT_BUNDLE.read_bytes())
    available = {
        p.model_id
        for p in release.profiles
        if p.provider == "anthropic" and p.family == "anthropic" and p.depth == "standard"
    }
    cases = []
    for newer, older in VERSIONS:
        for claim, actual in product((newer, older), repeat=2):
            cases.append(
                {
                    "claimed": claim,
                    "routed": actual,
                    "scenario": "same_model" if claim == actual else "version_swap",
                    "claim_in_bundle": claim in available,
                    "missing_references": [
                        k for k in dict.fromkeys((claim, actual)) if k not in available
                    ],
                }
            )
    changes = [row for row in cases if row["scenario"] == "version_swap"]
    return {
        "library_version": release.version,
        "version_directions": len(changes),
        "directions_with_claim_reference": sum(c["claim_in_bundle"] for c in changes),
        "directions_with_both_references": sum(not c["missing_references"] for c in changes),
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--priority", action="store_true", help="List all P0 targets including missing references"
    )
    group.add_argument(
        "--versions",
        action="store_true",
        help="Inventory version-swap directions and same-version controls, including missing references",
    )
    args = parser.parse_args()
    report = (
        version_plan() if args.versions else priority_plan() if args.priority else bundled_plan()
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
