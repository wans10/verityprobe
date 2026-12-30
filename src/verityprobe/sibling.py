"""Compare one declared ID with a fixed signed sibling. Never choose the rival by score."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import comb, log1p

from verityprobe.coded import CodedRow, align, coded
from verityprobe.models import FingerprintProfile, IdentificationDecision, IdentificationMatch
from verityprobe.probe_quality import consistent_row
from verityprobe.probes.single_token import get_probes_for_depth
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.routing import Answers, recorded_decoding
from verityprobe.stats import (
    compare_hard_probe_profiles,
    compare_stylometry_profiles,
    jensen_shannon_divergence,
)
from verityprobe.task_coverage import MIN_BEHAVIOR, task_coverage

# Two predeclared one-sided checks share a .005 budget for this diagnostic only.
LIMIT = 0.005 / 2
STANDARD = frozenset(p.probe_id for p in get_probes_for_depth("standard")[0])


@lru_cache(maxsize=2048)
def _allocations(groups: tuple[tuple[int, int], ...], n: int) -> tuple[tuple[int, int], ...]:
    """Count all equally likely selections by score, preserving multiplicities and ties."""
    table = {(0, 0): 1}
    for weight, frequency in groups:
        nxt = Counter()
        for (taken, score), count in table.items():
            for k in range(min(frequency, n - taken) + 1):
                nxt[taken + k, score + k * weight] += count * comb(frequency, k)
        table = nxt
    return tuple((score, count) for (taken, score), count in table.items() if taken == n)


def _direction(q: Answers, base: Answers, independent: Answers, n: int) -> tuple[float | None, int]:
    """Exact upper tail for movement away from base toward an independent panel.

    Condition on each pooled question and the third panel. No observed side
    labels enter the weights or the selection of informative questions.
    """
    total = {0: 1}
    observed = useful = 0
    for pid in sorted(q):
        a, b, prior = (side[pid].counts for side in (q, base, independent))
        groups: Counter[int] = Counter()
        local = 0
        for word, freq in (Counter(a) + Counter(b)).items():
            w = round(8 * log1p(2 * prior.get(word, 0) / freq))
            groups[w] += freq
            local += w * a.get(word, 0)
        if len(groups) < 2:
            continue
        useful += 1
        observed += local
        ways = _allocations(tuple(sorted(groups.items())), n)
        merged = Counter()
        for left, mass in total.items():
            for score, count in ways:
                merged[left + score] += mass * count
        total = merged
    if useful < 3:
        return None, useful
    return sum(m for s, m in total.items() if s >= observed) / comb(2 * n, n) ** useful, useful


def paired_evidence(query: Answers, claim: Answers, other: Answers, *, n: int = 10) -> dict:
    """Use aligned symbols. The five-draw option is for disjoint offline splits only."""
    panels = (query, claim, other)
    if (
        type(n) is not int
        or n not in (5, 10)
        or any(rows.keys() != STANDARD for rows in panels)
        or any(
            not consistent_row(k, row)
            or row.total_trials != n
            or row.error_count
            or sum(row.counts.values()) != n
            for rows in panels
            for k, row in rows.items()
        )
    ):
        return {"available": False, "reason": "incomplete"}
    if len({id(d.counts) for rows in panels for d in rows.values()}) != len(STANDARD) * 3 or any(
        sum(left[k].counts != right[k].counts for k in STANDARD) < 2
        for left, right in ((query, claim), (query, other), (claim, other))
    ):
        return {"available": False, "reason": "repeated"}
    toward_other, n_other = _direction(query, claim, other, n)
    toward_claim, n_claim = _direction(query, other, claim, n)
    data = {
        "toward_other_p": toward_other,
        "toward_claim_p": toward_claim,
        "informative_other": n_other,
        "informative_claim": n_claim,
        "threshold": LIMIT,
        "paired_answers": n * len(STANDARD),
    }
    if toward_other is None or toward_claim is None:
        return {**data, "available": False, "reason": "low_information"}

    def distances(panel):
        return [
            round(10000 * jensen_shannon_divergence(query[k].counts, panel[k].counts))
            for k in sorted(STANDARD)
        ]

    a, b = distances(claim), distances(other)
    gaps = [x - y for x, y in zip(a, b, strict=True)]
    # Require the same lead after dropping any single prompt. Distance is
    # descriptive and can veto a direction, never create a significant result.
    toward_a = toward_claim <= LIMIT
    toward_b = toward_other <= LIMIT
    if toward_a and toward_b:
        result = "both"
    elif toward_b and sum(gaps) > max(gaps):
        result = "other"
    elif toward_a and sum(gaps) < min(gaps):
        result = "claim"
    else:
        result = "unclear"
    return {
        **data,
        "available": True,
        "reason": result,
        "claim_jsd": round(sum(a) / (10000 * len(a)), 4),
        "other_jsd": round(sum(b) / (10000 * len(b)), 4),
    }


def tokenizer_agreement(query: FingerprintProfile, *refs: FingerprintProfile) -> tuple[int, int]:
    """Count comparable probe deltas and exact positive matches across all profiles."""
    profiles = (query, *refs)
    common = set(TOKENIZER_PAYLOADS)
    for p in profiles:
        if not p.tokenizer.available:
            return 0, 0
        common.intersection_update(p.tokenizer.deltas)
    exact = sum(
        all(
            type(p.tokenizer.deltas[k]) is int
            and p.tokenizer.deltas[k] > 0
            and p.tokenizer.deltas[k] == query.tokenizer.deltas[k]
            for p in profiles
        )
        for k in common
    )
    return len(common), exact


def sibling_check(
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
    *,
    unstable: bool,
) -> dict | None:
    """A secondary short-answer diagnostic. It never changes an identity or a main verdict."""
    if not coded(claim) or query.depth != "standard":
        return None
    peers = [p for p in candidates if p.family == claim.family and p.profile_id != claim.profile_id]
    if len(peers) != 1 or not coded(peers[0]):
        return None
    other = peers[0]
    pair = claim, other
    versions = {
        getattr(row, "_release_version", None) for p in pair for row in p.single_token.values()
    }
    if (
        claim.family == "unknown"
        or len(versions) != 1
        or None in versions
        or any(p.source != "official" or p.depth != "standard" for p in pair)
        or any(
            sum(c.model_id.strip().casefold() == p.model_id.strip().casefold() for c in candidates)
            != 1
            for p in pair
        )
    ):
        return None
    names = {"claim": claim.model_id, "other": other.model_id}

    def skip(reason):
        return {**names, "available": False, "reason": reason}

    if (
        unstable
        or coded(query)
        or any(
            p.provider == "mock"
            or p.source == "demo"
            or p.protocol_dna.constant_template_suspect
            or p.protocol_dna.mixed_backend_suspect
            or p.probe_pack_version != claim.probe_pack_version
            or p.schema_version != claim.schema_version
            for p in (query, *pair)
        )
    ):
        return skip("unstable")
    if (
        not recorded_decoding(query.sampling_settings)
        or query.sampling_settings["api_mode"] == "mock"
        or any(query.sampling_settings != p.sampling_settings for p in pair)
    ):
        return skip("settings")
    # Token counts are a veto, never a vote between siblings with the same tokenizer.
    shared, exact = tokenizer_agreement(query, *pair)
    if shared < 10 or shared != exact:
        return skip("tokenizer")
    if any(not isinstance(row, CodedRow) for p in pair for row in p.single_token.values()):
        return skip("incomplete")
    return {
        **names,
        **paired_evidence(
            query.single_token, align(claim, query).single_token, align(other, query).single_token
        ),
    }


def identification_comparison(
    query: FingerprintProfile,
    candidates: list[FingerprintProfile],
    ranks: list[IdentificationMatch],
    decision: IdentificationDecision,
) -> dict | None:
    """Give relative evidence for a supported family, never a fallback identity.

    The order of each pair is fixed by ID. Choosing a family from the same
    query makes this descriptive, so do not report nominal significance.
    """
    if decision.model_id is not None or query.depth != "standard" or not ranks:
        return None
    if decision.reason == "narrow_model_margin" and decision.level == "family":
        family = decision.family
    elif decision.reason == "incomparable_family" and decision.level == "unknown":
        family = decision.family_hint
    else:
        return None
    leader = ranks[0]
    if (
        not family
        or family == "unknown"
        or family != leader.family
        or leader.reference_gap is not None
        or not leader.compatible
        or not leader.sufficient_data
        or leader.sampling_mismatch
        or leader.composite_similarity < 0.88
        or leader.permutation_p is None
        or not 0.05 <= leader.permutation_p <= 1.0
        or any(m.conflicting_model_id for m in ranks)
        or any(m.compatible for m in ranks[1:])
    ):
        return None
    pair = sorted((p for p in candidates if p.family == family), key=lambda p: p.model_id)
    if len(pair) != 2 or not all(coded(p) and task_coverage(p)["sufficient"] for p in pair):
        return None
    a, b = pair
    if {m.profile_id for m in ranks if m.family == family} != {a.profile_id, b.profile_id}:
        return None
    for p in pair:
        style = compare_stylometry_profiles(query.stylometry, p.stylometry)
        hard = compare_hard_probe_profiles(query.hard_probes, p.hard_probes)
        if style["shared_tasks"] < MIN_BEHAVIOR or not hard["available"]:
            return None
    check = sibling_check(query, a, candidates, unstable=False)
    if not check or not check["available"] or check["reason"] not in ("claim", "other"):
        return None
    closer, farther = (a, b) if check["reason"] == "claim" else (b, a)
    if closer.profile_id != leader.profile_id:
        return None
    return {
        "closer": closer.model_id,
        "alternative": farther.model_id,
        "paired_answers": check["paired_answers"],
        "library_version": next(iter(a.single_token.values()))._release_version,
    }
