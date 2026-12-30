"""Secondary comparison against a preassigned sibling. Never issue an authenticity verdict."""

from __future__ import annotations

import math
from collections.abc import Callable

from verityprobe.coded import align, coded
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.pair_id import MIN_SEPARATION, separation, stable_direction
from verityprobe.sibling import LIMIT, sibling_check
from verityprobe.stats import _distribution_status, fuse_verification_verdict
from verityprobe.task_coverage import task_coverage
from verityprobe.task_routing import task_routing


def _p(value: object, low: float, high: float) -> bool:
    return (
        type(value) in (int, float) and math.isfinite(value) and 0 < value <= high and value >= low
    )


def sibling_retest(
    query: FingerprintProfile,
    claim: FingerprintProfile,
    refs: list[FingerprintProfile],
    short: dict,
    verdict: str,
    *,
    compare: Callable,
    observed: dict | None = None,
) -> dict | None:
    """Return a retest lead only when the rival passes the ordinary checks.

    The same observations are reused. A lead must never override a warning, become
    a second vote, or affect the attribution, confidence or billing path.
    """
    if (
        verdict not in ("SUSPICIOUS_MODIFIED", "FAKE_SPOOFED")
        or not coded(claim)
        or not any(p is claim for p in refs)
        or not short.get("sufficient_data")
        or short.get("paired_answers") != 180
        or short.get("within_scan", {}).get("suspect")
        or short.get("template_suspect")
        or not _p(short.get("permutation_p"), 0, 0.002)
        or not 0.06 <= short.get("excess_jsd", 0) <= 1
        or _distribution_status(short) != "fail"
    ):
        return None
    # Do not pick a rival from observed rankings, endpoint names or model echoes.
    peers = [p for p in refs if p.family == claim.family and p is not claim]
    if len(peers) != 1:
        return None
    other = peers[0]
    if (
        not coded(other)
        or other.profile_id == claim.profile_id
        or any(not task_coverage(p)["sufficient"] for p in (query, claim, other))
        or other.provider != claim.provider
    ):
        return None
    check = sibling_check(query, claim, refs, unstable=False)
    if (
        not check
        or not check.get("available")
        or check.get("reason") != "other"
        or check.get("other") != other.model_id
        or not _p(check.get("toward_other_p"), 0, LIMIT)
        or not _p(check.get("toward_claim_p"), 0.05, 1)
    ):
        return None
    near, far = align(other, query), align(claim, query)
    args = (query.single_token, near.single_token, far.single_token)
    margin = separation(*args)
    if not math.isfinite(margin) or margin < MIN_SEPARATION or not stable_direction(*args):
        return None
    alt, tok, style, hard, tail = compare(query, near, refs, registry=True)
    if (
        not alt.get("sufficient_data")
        or alt.get("paired_answers") != 180
        or not _p(alt.get("permutation_p"), 0.05, 1)
        or fuse_verification_verdict(alt, tok, style, query.protocol_dna, hard, tail)[0]
        != "VERIFIED_GENUINE"
    ):
        return None
    tasks = task_routing(query, other, refs, observed=observed, stable=True)
    if tasks.get("status") == "review":
        return None
    return {
        "alternative": other.model_id,
        "claim_p": short["permutation_p"],
        "alternative_p": alt["permutation_p"],
        "separation": round(margin, 4),
        "stable_prompts": 18,
        "same_samples": True,
    }


def attach_sibling_retest(report: VerificationReport, lead: dict | None) -> None:
    if (
        not lead
        or report.mode != "registry"
        or report.verdict not in ("SUSPICIOUS_MODIFIED", "FAKE_SPOOFED")
        or report.reference_info.get("sampling_mismatch")
        or report.reference_info.get("task_routing", {}).get("status") == "review"
    ):
        return
    alt = lead["alternative"]
    report.reference_info["sibling_retest"] = lead
    report.summary_zh += (
        f" 建议优先对照 {alt} 复测。同一批样本与该参考未见明显差异，"
        "逐一去掉任意一道短答题后仍偏向该型号。实际型号可能不在库中，仍需独立核验。"
    )
    report.summary_en += (
        f" Retest against {alt} first. The same sample showed no substantial difference from "
        "that reference and favored it after dropping each short prompt in turn. "
        "The actual model may be absent from the library. Verify with fresh samples."
    )
