"""Offline matched-reference experiment. No extra inference or identity override."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from verityprobe.coded import coded
from verityprobe.engine import _compare_layers
from verityprobe.models import FingerprintProfile, SingleTokenDistribution
from verityprobe.probe_quality import consistent_row
from verityprobe.routing import Answers, family_counts, recorded_decoding, routing_test
from verityprobe.sibling import STANDARD, _allocations, tokenizer_agreement
from verityprobe.stats import (
    _distribution_status,
    _tokenizer_status,
    compare_single_token_profiles,
    compare_tokenizer_profiles,
    compute_api_tail_audit,
    fuse_verification_verdict,
    jensen_shannon_divergence,
)
from verityprobe.task_coverage import task_coverage

if __package__:
    from .holdout_identification import Panel, grade, hide, load, measure, signature
else:
    from holdout_identification import Panel, grade, hide, load, measure, signature


def _complete(p: FingerprintProfile) -> bool:
    return (
        not coded(p)
        and p.depth == "standard"
        and p.single_token.keys() == STANDARD
        and not p.protocol_dna.constant_template_suspect
        and not p.protocol_dna.mixed_backend_suspect
        and task_coverage(p)["sufficient"]
        and recorded_decoding(p.sampling_settings)
        and all(
            consistent_row(k, d)
            and d.total_trials == 10
            and not d.error_count
            and sum(d.counts.values()) == 10
            for k, d in p.single_token.items()
        )
    )


def merge(a: FingerprintProfile, b: FingerprintProfile) -> Answers:
    """Merge only the short-answer counts of two independently measured panels."""
    if (
        a.model_id != b.model_id
        or a.family != b.family
        or a.provider != b.provider
        or a.sampling_settings != b.sampling_settings
        or a.probe_pack_version != b.probe_pack_version
        or a.schema_version != b.schema_version
        or not _complete(a)
        or not _complete(b)
        or signature(a) == signature(b)
    ):
        raise ValueError("Incompatible reference pair")
    return {
        k: SingleTokenDistribution(
            probe_id=k,
            counts=dict(Counter(a.single_token[k].counts) + Counter(b.single_token[k].counts)),
            total_trials=20,
        )
        for k in sorted(STANDARD)
    }


def direction(query: Answers, base: Answers, other: Answers) -> float | None:
    """Condition on query + base for each prompt, with independent competing counts.

    Each allocation of the query labels is equally likely under exchangeability.
    The integer weights and informative-prompt filter depend only on the union
    and the independent panel. Reuse the exact integer allocation counter.
    """
    if not query or query.keys() != base.keys() or base.keys() != other.keys():
        return None
    total = {0: 1}
    observed = used = 0
    denom = 1
    for key in sorted(query):
        blocks = (query[key], base[key], other[key])
        if any(
            not consistent_row(key, d)
            or d.error_count
            or sum(d.counts.values()) != d.total_trials
            or not 1 <= d.total_trials <= 20
            for d in blocks
        ):
            return None
        a, b, c = (d.counts for d in blocks)
        nq = blocks[0].total_trials
        size = nq + blocks[1].total_trials
        bins = Counter()
        local = 0
        for word, count in (Counter(a) + Counter(b)).items():
            w = round(8 * math.log1p(size * c.get(word, 0) / (blocks[2].total_trials * count)))
            local += w * a.get(word, 0)
            bins[w] += count
        if len(bins) < 2:
            continue
        observed += local
        ways = _allocations(tuple(sorted(bins.items())), nq)
        partial = Counter()
        for i, n in total.items():
            for j, m in ways:
                partial[i + j] += n * m
        total = partial
        used += 1
        denom *= math.comb(size, nq)
    return sum(n for x, n in total.items() if x >= observed) / denom if used >= 3 else None


def contrast(q: Answers, near: Answers, far: Answers, rivals: int) -> dict:
    if (
        type(rivals) is not int
        or rivals < 1
        or not q
        or q.keys() != near.keys()
        or q.keys() != far.keys()
    ):
        raise ValueError("Unaligned comparison")
    support = direction(q, far, near)
    reverse = direction(q, near, far)
    gaps = [
        round(10000 * jensen_shannon_divergence(q[k].counts, far[k].counts))
        - round(10000 * jensen_shannon_divergence(q[k].counts, near[k].counts))
        for k in q
    ]
    stable = sum(gaps) > max(gaps)
    return {
        "support": support,
        "reverse": reverse,
        "stable": stable,
        "separated": bool(
            stable
            and support is not None
            and 0 <= support <= 0.005 / rivals
            and reverse is not None
            and 0.05 <= reverse <= 1
        ),
    }


def _route_flags(route: dict) -> tuple[bool, bool, bool]:
    extra = route.get("supplement", {})
    return (
        bool(route.get("suspect")),
        bool(extra.get("suspect")),
        bool(extra.get("joint", {}).get("suspect")),
    )


def _isolated(q, ref, bank):
    """An isolated joint flag remains a review. Never hide another alert."""
    short, tok, style, hard, tail = _compare_layers(q, ref, list(bank.values()), registry=True)
    route = short.get("routing", {})
    if _route_flags(route) != (False, False, True):
        return False
    extra = route["supplement"]
    # A diagnostic ablation on an in-memory copy. The original verdict is retained.
    stripped = {
        **short,
        "routing": {
            **route,
            "supplement": {**extra, "joint": {**extra["joint"], "suspect": False}},
        },
    }
    return (
        fuse_verification_verdict(stripped, tok, style, q.protocol_dna, hard, tail)[0]
        == "VERIFIED_GENUINE"
    )


def pooled_check(
    q: FingerprintProfile, ref: FingerprintProfile, counts: Answers, a: Panel, b: Panel
) -> dict:
    # Use both panels for other-family contrast weights. Their order cannot decide the alert.
    group = family_counts(ref, list(a.values()))
    for family, probes in family_counts(ref, list(b.values())).items():
        for pid, c in probes.items():
            group.setdefault(family, {}).setdefault(pid, Counter()).update(c)
    short = compare_single_token_profiles(q.single_token, counts, n_permutations=9999)
    route = routing_test(
        q.single_token, counts, group, supplemental=True, registry=True, n_permutations=9999
    )
    tail = compute_api_tail_audit(q.single_token, counts)
    flags = _route_flags(route)
    status = _distribution_status({**short, "routing": route})
    p = short["permutation_p"]
    complete = (
        short["sufficient_data"]
        and short["paired_answers"] == 180
        and route.get("available")
        and "joint" in route.get("supplement", {})
        and tail["available"]
    )
    return {
        "distance": short["mean_jsd"],
        "excess": short["excess_jsd"],
        "p": p,
        "route": any(flags),
        "tail": tail["partial_substitution_suspect"],
        "clean": bool(
            complete
            and status == "pass"
            and p is not None
            and 0.05 <= p <= 1
            and not any(flags)
            and not tail["partial_substitution_suspect"]
        ),
        "separated": bool(
            short["sufficient_data"]
            and p is not None
            and 0 < p <= 0.002
            and short["excess_jsd"] >= 0.06
        ),
    }


def _eligible_family(q, a, b):
    if (
        not _complete(q)
        or a.keys() != b.keys()
        or len({p.family for p in a.values()}) < 2
        or len({p.model_id.casefold() for p in a.values()}) != len(a)
        or any(
            (p.model_id, p.family, p.provider, p.sampling_settings)
            != (b[k].model_id, b[k].family, b[k].provider, b[k].sampling_settings)
            for k, p in a.items()
        )
    ):
        return []
    aligned = []
    for k, p in a.items():
        refs = (p, b[k])
        if any(
            not _complete(r)
            or r.probe_pack_version != q.probe_pack_version
            or r.schema_version != q.schema_version
            or r.family == "unknown"
            for r in refs
        ):
            return []
        if all(n >= 10 and n == m for n, m in (tokenizer_agreement(q, r) for r in refs)):
            aligned.append(k)
        elif any(
            _tokenizer_status(compare_tokenizer_profiles(q.tokenizer, r.tokenizer)) != "fail"
            for r in refs
        ):
            return []
    if len(aligned) < 2 or len({a[k].family for k in aligned}) != 1:
        return []
    if any(a[k].sampling_settings != q.sampling_settings for k in aligned):
        return []
    if set(aligned) != {k for k, p in a.items() if p.family == a[aligned[0]].family}:
        return []
    return sorted(aligned)


def analyze(query: FingerprintProfile, a: Panel, b: Panel) -> dict:
    """The true labels may only be used by the caller for grading and withholding."""
    absent = {"candidate": None, "review": False, "reason": "controls", "comparisons": {}}
    if not _complete(query):
        return absent
    q = hide(query)
    peers = _eligible_family(q, a, b)
    if not peers:
        return absent
    ids = [signature(q), *(signature(bank[k]) for k in peers for bank in (a, b))]
    if len(ids) != len(set(ids)):
        return {**absent, "reason": "duplicate"}
    pooled = {k: merge(a[k], b[k]) for k in peers}
    report = {}
    for k in peers:
        stats = pooled_check(q, a[k], pooled[k], a, b)
        statuses = [measure(q, bank[k], bank)["verdict"] for bank in (a, b)]
        review = "SUSPICIOUS_MODIFIED" in statuses
        usable = "VERIFIED_GENUINE" in statuses and all(
            verdict == "VERIFIED_GENUINE"
            or (verdict == "SUSPICIOUS_MODIFIED" and _isolated(q, bank[k], bank))
            for bank, verdict in zip((a, b), statuses, strict=True)
        )
        report[k] = {
            **stats,
            "first": statuses[0],
            "second": statuses[1],
            "review": review,
            "usable": usable,
        }
    possible = []
    for k in peers:
        if not report[k]["clean"] or not report[k]["usable"]:
            continue
        checks = {
            i: contrast(q.single_token, pooled[k], pooled[i], len(peers) - 1)
            for i in peers
            if i != k and not report[i]["separated"]
        }
        report[k]["contrasts"] = checks
        if all(row["separated"] for row in checks.values()):
            possible.append(k)
    if len(possible) != 1:
        return {**absent, "comparisons": report, "reason": "ambiguous"}
    key = possible[0]
    review = report[key]["review"]
    return {
        "candidate": a[key].model_id,
        "review": review,
        "reason": "review" if review else "supported",
        "comparisons": report,
    }


def study(a: Panel, b: Panel, queries: Panel) -> dict:
    """Summarize ID accuracy, keeping review-only candidates separate."""
    if not queries or len({p.family for p in a.values()}) < 3 or a.keys() != b.keys():
        raise ValueError("Expected queries and matched reference inventories")
    for k, p in a.items():
        merge(p, b[k])
    signatures = [signature(p) for group in (a, b, queries) for p in group.values()]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Duplicate count table")
    results = {
        label: Counter(right=0, wrong=0, skip=0, review_right=0, review_wrong=0)
        for label in ("all", "without_id", "without_family")
    }
    for query in queries.values():
        name = query.model_id.casefold()
        if name in a and a[name].family != query.family:
            raise ValueError("Conflicting family")
        for label, summary in results.items():
            omitted = set()
            if label == "without_id":
                omitted = {k for k, p in a.items() if p.model_id.casefold() == name}
            elif label == "without_family":
                omitted = {k for k, p in a.items() if p.family == query.family}
            if label != "all" and not omitted:
                continue
            left = {k: p for k, p in a.items() if k not in omitted}
            right = {k: p for k, p in b.items() if k not in omitted}
            result = analyze(query, left, right)
            category = grade(result["candidate"], query.model_id)
            summary[("review_" if result["review"] else "") + category] += 1
    return {
        "results": results,
        "evaluated": {label: sum(c.values()) for label, c in results.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("primary", "secondary", "queries"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()
    try:
        out = study(load(args.primary), load(args.secondary), load(args.queries))
    except (OSError, ValueError):
        parser.error("Expected independent, complete and compatible standard profile exports.")
    print(json.dumps(out, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
