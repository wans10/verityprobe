"""Offline comparison of fixed reference panels against independent validation profiles.

Use only standard, sanitized, *unsigned* profile exports. Do not mix these results
with formal attribution or with the separately distributed signed library.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from verityprobe.engine import _compare_layers, _defer_attribution
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.public_registry import audit_public
from verityprobe.routing import recorded_decoding
from verityprobe.sibling import STANDARD
from verityprobe.stats import (
    _distribution_status,
    _tokenizer_status,
    assess_identification,
    compare_tokenizer_profiles,
    fuse_verification_verdict,
    rank_candidate_models,
    sampling_settings_differ,
    select_references,
)
from verityprobe.task_coverage import task_coverage
from verityprobe.task_routing import attach_task_routing, task_routing

Panel = dict[str, FingerprintProfile]
Rows = dict[str, dict]


def hide(p: FingerprintProfile) -> FingerprintProfile:
    """Discard labels, echo fields, URL, clock, source and other channel identifiers."""
    return FingerprintProfile(
        profile_id="hidden",
        model_id="hidden",
        family="unknown",
        provider="openai_compat",
        display_name="hidden",
        depth=p.depth,
        probe_pack_version=p.probe_pack_version,
        sampling_settings=p.sampling_settings,
        single_token=p.single_token,
        tokenizer=p.tokenizer,
        stylometry=p.stylometry,
        hard_probes=p.hard_probes,
    )


def measure(q: FingerprintProfile, ref: FingerprintProfile, panel: Panel) -> dict:
    """Recompute family-dependent screens when a reference is withheld."""
    refs = list(panel.values())
    short, tok, style, hard, tail = _compare_layers(q, ref, refs, registry=True)
    mismatch = sampling_settings_differ(q.sampling_settings, ref.sampling_settings)
    verdict = fuse_verification_verdict(
        short, tok, style, q.protocol_dna, hard, tail, sampling_mismatch=mismatch
    )[0]
    report = VerificationReport(
        mode="registry",
        report_id="research",
        target_base_url="",
        claimed_model=ref.model_id,
        verdict=verdict,
        confidence=0,
        composite_similarity=None,
    )
    attach_task_routing(
        report,
        task_routing(
            q,
            ref,
            refs,
            stable=bool(short.get("sufficient_data")) and not _defer_attribution(short, verdict),
        ),
    )
    return {
        "verdict": report.verdict,
        "short": _distribution_status(short),
        "p": short["permutation_p"],
        "distance": short["mean_jsd"],
        "excess": short["excess_jsd"],
        "meter": _tokenizer_status(tok),
    }


def _valid_p(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 < value <= 1


def _select(q: FingerprintProfile, panel: Panel, rows: Rows, cut: float) -> str | None:
    if (
        not task_coverage(q)["sufficient"]
        or set(panel) != set(rows)
        or not recorded_decoding(q.sampling_settings)
        or len({p.family for p in panel.values()}) < 2
        or len({p.model_id.strip().casefold() for p in panel.values()}) != len(panel)
    ):
        return None
    same = []
    for k, p in panel.items():
        t = compare_tokenizer_profiles(q.tokenizer, p.tokenizer)
        if t["num_probes"] >= 10 and all(x["match"] for x in t["comparisons"]):
            same.append(k)
        elif rows[k]["meter"] != "fail":
            return None
    if len(same) < 2 or len({panel[k].family for k in same}) != 1:
        return None
    family = panel[same[0]].family
    if set(same) != {k for k, p in panel.items() if p.family == family}:
        return None
    if any(
        panel[k].sampling_settings != q.sampling_settings or not _valid_p(rows[k]["p"])
        for k in same
    ):
        return None
    good = [k for k in same if rows[k]["verdict"] == "VERIFIED_GENUINE" and rows[k]["p"] >= cut]
    if len(good) != 1 or any(
        rows[k]["short"] != "fail" or rows[k]["p"] > 0.002 for k in same if k != good[0]
    ):
        return None
    return panel[good[0]].model_id


def research_choice(q: FingerprintProfile, a: Panel, b: Panel, left: Rows, right: Rows) -> dict:
    """Both panels must support the same candidate. Never select by the highest p."""
    if a.keys() != b.keys() or any(
        (a[k].model_id, a[k].family, a[k].sampling_settings)
        != (b[k].model_id, b[k].family, b[k].sampling_settings)
        for k in a
    ):
        raise ValueError("Reference inventories differ")
    first = _select(q, a, left, 0.05)
    second = _select(q, b, right, 0.05)
    winner = first or second
    if winner is not None and (
        winner != _select(q, a, left, 0.01) or winner != _select(q, b, right, 0.01)
    ):
        winner = None
    return {"first": first, "second": second, "joint": winner}


def grade(value: str | None, actual: str) -> str:
    return (
        "skip" if value is None else "right" if value.casefold() == actual.casefold() else "wrong"
    )


def evaluate(query: FingerprintProfile, a: Panel, b: Panel) -> tuple[dict, Rows, Rows]:
    """The query's label is used only after scoring, to grade the result."""
    q = hide(query)
    left = {k: measure(q, r, a) for k, r in a.items()}
    right = {k: measure(q, r, b) for k, r in b.items()}
    choices = research_choice(q, a, b, left, right)
    _, rank = rank_candidate_models(q, list(a.values()))
    formal = assess_identification(rank)
    choices["default"] = formal.model_id
    scores = {k: grade(v, query.model_id) for k, v in choices.items()}
    return scores, left, right


def signature(p: FingerprintProfile) -> tuple:
    return tuple((k, tuple(sorted(r.counts.items()))) for k, r in sorted(p.single_token.items()))


def load(folder: Path) -> Panel:
    report, refs = audit_public(folder)
    if report["rejected"] or not refs:
        raise ValueError("Expected valid sanitized profiles")
    selected = select_references(
        refs, probe_pack_version=refs[0].probe_pack_version, simulated=False
    )
    if len(selected) != len(refs) or any(
        p.depth != "standard"
        or not task_coverage(p)["sufficient"]
        or p.protocol_dna.model_echo_mismatch
        or p.protocol_dna.official_model_exists is False
        or not p.tokenizer.available
        or len(p.tokenizer.deltas) < 10
        or p.single_token.keys() != STANDARD
        or any(
            r.total_trials != 10 or r.error_count or sum(r.counts.values()) != 10
            for r in p.single_token.values()
        )
        for p in refs
    ):
        raise ValueError("Requires complete standard panels")
    return {p.model_id.casefold(): p for p in refs}


def study(primary: Panel, secondary: Panel, queries: Panel) -> dict:
    if primary.keys() != secondary.keys() or len({p.family for p in primary.values()}) < 3:
        raise ValueError("Expected matching inventories with at least three families")
    if not queries or any(
        k in primary and primary[k].family != q.family for k, q in queries.items()
    ):
        raise ValueError("Missing queries or contradictory family labels")
    originals = {signature(p) for p in primary.values()}
    if any(
        signature(p) in originals or p.profile_id != primary[k].profile_id
        for k, p in secondary.items()
    ):
        raise ValueError("Duplicate or inconsistent reference")
    observed = {signature(p) for p in queries.values()}
    if observed & (originals | {signature(p) for p in secondary.values()}):
        raise ValueError("Query appears in the reference data")
    counts = {
        key: {k: Counter(right=0, wrong=0, skip=0) for k in ("default", "first", "second", "joint")}
        for key in ("all", "without_id", "without_family")
    }
    for q in queries.values():
        for key, group in counts.items():
            if key == "without_id" and q.model_id.casefold() not in primary:
                continue
            if key == "without_family" and not any(p.family == q.family for p in primary.values()):
                continue
            keep = {
                k
                for k, p in primary.items()
                if not (
                    key == "without_id"
                    and p.model_id.casefold() == q.model_id.casefold()
                    or key == "without_family"
                    and p.family == q.family
                )
            }
            a = {k: v for k, v in primary.items() if k in keep}
            b = {k: v for k, v in secondary.items() if k in keep}
            grades, _, _ = evaluate(q, a, b)
            for name, result in grades.items():
                group[name][result] += 1
    return {
        "references": len(primary),
        "queries": len(queries),
        "evaluated": {key: sum(v["default"].values()) for key, v in counts.items()},
        "results": counts,
    }


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "secondary", "queries"):
        arg.add_argument("--" + name, required=True, type=Path)
    opts = arg.parse_args()
    try:
        result = study(load(opts.primary), load(opts.secondary), load(opts.queries))
    except (OSError, ValueError):
        arg.error("Use three valid, independent standard profile directories.")
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
