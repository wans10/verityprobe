"""Check for a coherent shift towards a single same-family reference.

This is a conditional test of a declared reference. The reference count is
fixed before scoring and includes every same-family competitor. The output
never assigns a model identity or treats shared samples as additional calls.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from verityprobe.coded import align, coded, signed_version
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.pair_id import MIN_SEPARATION, separation, stable_direction
from verityprobe.prompt_shift import CHOICES, OTHER, _comparable
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD, _direction, paired_evidence, tokenizer_agreement
from verityprobe.stats import fuse_verification_verdict
from verityprobe.task_routing import task_routing


def _probability(value: object, low: float, high: float) -> bool:
    return type(value) in (float, int) and 0 < value <= high and value >= low


def _support(query: Answers, claim: Answers, rival: Answers, k: int) -> dict | None:
    """Conditional direction for one rival. Reject cache- or single-prompt effects."""
    check = paired_evidence(query, claim, rival)
    toward = check.get("toward_other_p")
    reverse = check.get("toward_claim_p")
    if (
        not check.get("available")
        or check.get("reason") != "other"
        or not _probability(toward, 0, 0.001 / k)
        or not _probability(reverse, 0.05, 1)
    ):
        return None

    groups = (
        CHOICES,
        OTHER,
        frozenset(pid for pid in STANDARD if len(query[pid].counts) > 1),
    )
    values = []
    for ids in groups:
        p, _ = _direction({pid: query[pid] for pid in ids}, claim, rival, 10)
        if not _probability(p, 0, 0.05 / k):
            return None
        values.append(p)
    margin = separation(query, rival, claim)
    if (
        not math.isfinite(margin)
        or margin < MIN_SEPARATION
        or not stable_direction(query, rival, claim)
    ):
        return None
    return {
        "toward_p": toward,
        "reverse_p": reverse,
        "choice_p": values[0],
        "other_p": values[1],
        "varying_p": values[2],
        "varying_prompts": len(groups[2]),
        "separation": round(margin, 4),
    }


def _alternatives(
    query: FingerprintProfile, ref: FingerprintProfile, refs: list[FingerprintProfile]
) -> list[FingerprintProfile]:
    """Never shrink the comparison set after seeing the measurements."""
    group = [p for p in refs if p.family == ref.family]
    if (
        ref.family == "unknown"
        or not 2 <= len(group) <= 4
        or not any(p is ref for p in group)
        or len({p.profile_id for p in group}) != len(group)
        or any(
            p.provider != ref.provider
            or coded(p) != coded(ref)
            or signed_version(p) != signed_version(ref)
            or not p.model_id.strip()
            or sum(r.model_id.strip().casefold() == p.model_id.strip().casefold() for r in refs)
            != 1
            or not _comparable(query, p)
            for p in group
        )
    ):
        return []
    peers = [p for p in group if p is not ref]
    for p in peers:
        shared, exact = tokenizer_agreement(query, ref, p)
        if shared < 10 or exact != shared:
            return []
    return peers


def directional_shift(
    query: FingerprintProfile,
    ref: FingerprintProfile,
    refs: list[FingerprintProfile],
    *,
    compare: Callable,
    observed: dict | None = None,
) -> dict | None:
    """Apply the full screen to each rival. Require exactly one qualifying contrast."""
    peers = _alternatives(query, ref, refs)
    if not peers:
        return None
    far = align(ref, query)
    qualified = None
    for p in peers:
        near = align(p, query)
        support = _support(query.single_token, far.single_token, near.single_token, len(peers))
        if not support:
            continue
        alt, tok, style, hard, tail = compare(query, near, refs, registry=True)
        if (
            not alt.get("sufficient_data")
            or alt.get("paired_answers") != 180
            or not _probability(alt.get("permutation_p"), 0.05, 1)
            or fuse_verification_verdict(alt, tok, style, query.protocol_dna, hard, tail)[0]
            != "VERIFIED_GENUINE"
            or task_routing(query, p, refs, observed=observed, stable=True).get("status")
            == "review"
        ):
            continue
        if qualified is not None:
            return None
        qualified = {
            **support,
            "rivals": len(peers),
            "alternative_p": alt["permutation_p"],
            "same_samples": True,
            "reference": "signed" if coded(ref) else "local",
        }
    return qualified


def attach_directional_shift(
    report: VerificationReport,
    query: FingerprintProfile,
    ref: FingerprintProfile,
    refs: list[FingerprintProfile],
    *,
    compare: Callable,
    observed: dict | None = None,
) -> None:
    info = report.reference_info
    # The preceding group screen records an untriggered result only after
    # checking stability, coverage, decoding, the claim and long-task vetoes.
    shift = info.get("prompt_shift")
    if (
        report.mode != "registry"
        or report.verdict != "SUSPICIOUS_MODIFIED"
        or report.similarity_status != "measured"
        or not isinstance(shift, dict)
        or shift.get("triggered") is not False
        or shift.get("same_samples") is not True
        or shift.get("original_verdict") != report.verdict
        or info.get("boundary_recheck")
        or info.get("sampling_mismatch") is not False
        or info.get("metering_review")
        or info.get("count_conflict")
        or info.get("task_routing", {}).get("status") == "review"
    ):
        return
    layer = next((s for s in report.layers if s.name == "single_token"), None)
    if not layer or not layer.available or layer.status != "fail":
        return
    short = layer.details
    if (
        not short.get("sufficient_data")
        or short.get("paired_answers") != 180
        or short.get("within_scan", {}).get("suspect")
        or short.get("template_suspect")
        or short.get("reference_window", {}).get("suspect")
        or not _probability(short.get("permutation_p"), 0, 0.002)
        or not _probability(short.get("excess_jsd"), 0.06, 1)
    ):
        return
    check = directional_shift(query, ref, refs, compare=compare, observed=observed)
    if not check:
        return
    info["directional_shift"] = {**check, "original_verdict": report.verdict}
    report.verdict = "FAKE_SPOOFED"
    report.summary_zh = (
        "两组短答都偏向同一份同厂商参考，疑似换模。排除每次回答相同的题目后，偏移仍在。"
        "这项复核沿用同一批回答，不能确定真实型号。请核对版本、缓存和系统设置后独立复测。 "
        + report.summary_zh
    )
    report.summary_en = (
        "Both prompt groups favor the same alternative from this provider. Possible substitution. "
        "The shift persists after dropping prompts with identical replies on every draw. "
        "This reuses the same sample and cannot identify the model. Check the version, caching "
        "and system settings before retesting. " + report.summary_en
    )
