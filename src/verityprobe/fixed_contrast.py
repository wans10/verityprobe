"""Additional, declaration-specific contrast for complete V3 scans.

The routed identity is never assigned here. A peer is a fixed, independent
reference in each conditional test, with a correction for all three peers.
"""

from __future__ import annotations

import math

from verityprobe.coded import coded
from verityprobe.cross_provider import _original_panel
from verityprobe.directional_shift import _alternatives
from verityprobe.family_review import MAX_DISTANCE, _panel
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD, _direction, paired_evidence
from verityprobe.stats import jensen_shannon_divergence
from verityprobe.task_coverage import task_coverage
from verityprobe.within_provider import _distance_gaps, _metered_tasks, _records, _tail

RIVALS = 3


def _probability(p: object, upper: float = 1) -> bool:
    return type(p) in (float, int) and 0 < p <= upper


def _peer_tails(
    rows: Answers, peer: Answers, *, keys: frozenset[str] = STANDARD
) -> tuple[float, float]:
    """Both inclusive tails. A near-copy may be as uninformative as a bad fit."""
    evidence = _records(rows, peer, keys=keys)
    high = _tail(evidence, keys)
    # Reverse integer scores as well as each histogram to avoid cancellation
    # from subtracting a probability close to 1. The observed tie stays in both.
    flipped = {k: (len(hist) - 1 - score, hist[::-1]) for k, (score, hist) in evidence.items()}
    return high, _tail(flipped, keys)


def contrast(rows: Answers, claim: Answers, others: list[Answers]) -> dict | None:
    """Numerical kernel. Inputs must already be validated and symbol-aligned."""
    if len(others) != RIVALS:
        return None
    varying = frozenset(k for k in STANDARD if len(rows[k].counts) > 1)
    if len(varying) < 8 or min(len(varying & group) for group in (CHOICES, OTHER)) < 3:
        return None
    # Full-panel distance selects one candidate. No backup if that candidate
    # fails any test. Nominal error budgets still cover all three alternatives.
    distances = [
        math.fsum(jensen_shannon_divergence(rows[k].counts, r[k].counts) for k in STANDARD)
        / len(STANDARD)
        for r in others
    ]
    if not all(math.isfinite(x) and 0 < x <= 1 for x in distances):
        return None
    first, second, _ = sorted(range(RIVALS), key=distances.__getitem__)
    if distances[first] > MAX_DISTANCE or distances[second] - distances[first] <= 1e-12:
        return None
    peer = others[first]
    gaps = _distance_gaps(rows, claim, peer)
    if not gaps:
        return None
    js, tv = gaps
    margin = (math.fsum(js.values()) - max(js.values())) / (len(STANDARD) - 1)
    if not margin > 1e-12 or sum(tv.values()) <= 0 or math.fsum(js[k] for k in varying) <= 1e-12:
        return None
    # Test the declared distribution first, without using the alternative
    # to choose questions. An isolated shift is not evidence of a full swap.
    table = _records(rows, claim)
    overall = _tail(table, STANDARD)
    if not _probability(overall, 0.005):
        return None
    alt, close = _peer_tails(rows, peer)
    if not all(_probability(v) and v >= 0.01 for v in (alt, close)):
        return None
    evidence = paired_evidence(rows, claim, peer)
    toward = evidence.get("toward_other_p")
    reverse = evidence.get("toward_claim_p")
    if (
        evidence.get("reason") != "other"
        or not _probability(toward, 0.001 / RIVALS)
        or not _probability(reverse)
        or reverse < 0.05
    ):
        return None

    def subset(keys):
        return _direction({k: rows[k] for k in keys}, claim, peer, 10)[0]

    varying_p = subset(varying)
    if not _probability(varying_p, 0.05 / RIVALS):
        return None
    worst = 0.0
    for k in sorted(STANDARD):
        p = subset(STANDARD - {k})
        if not _probability(p, 0.05 / RIVALS):
            return None
        worst = max(worst, p)
    return {
        "rivals": RIVALS,
        "overall_p": overall,
        "peer_p": alt,
        "peer_lower_p": close,
        "toward_p": toward,
        "reverse_p": reverse,
        "varying_p": varying_p,
        "max_direction_p": worst,
        "min_distance_gap": margin,
        "varying_prompts": len(varying),
    }


def _eligible(report: VerificationReport, ref: FingerprintProfile) -> bool:
    info = report.reference_info
    if (
        report.mode != "registry"
        or report.verdict != "SUSPICIOUS_MODIFIED"
        or report.similarity_status != "measured"
        or info.get("library_version") != 3
        or info.get("sampling_mismatch") is not False
        or info.get("profile_id") != ref.profile_id
        or info.get("model_id") != ref.model_id
        or not coded(ref)
        or info.get("task_routing", {}).get("status") == "review"
        or any(
            info.get(k)
            for k in (
                "fixed_contrast",
                "boundary_recheck",
                "metering_review",
                "count_conflict",
                "claim_check",
                "directional_shift",
                "sibling_retest",
                "short_contrast",
                "broad_shift",
            )
        )
        or any(
            info.get(k, {}).get("triggered")
            for k in ("prompt_shift", "within_provider", "direct_substitution")
        )
    ):
        return False
    layer = next((s for s in report.layers if s.name == "single_token"), None)
    if not layer or not layer.available or layer.status not in ("pass", "warn", "fail"):
        return False
    short = layer.details
    excess = short.get("excess_jsd")
    return bool(
        short.get("sufficient_data")
        and short.get("paired_answers") == 180
        and not short.get("template_suspect")
        and not short.get("within_scan", {}).get("suspect")
        and not short.get("reference_window", {}).get("suspect")
        and _probability(short.get("permutation_p"), 0.005)
        and type(excess) in (float, int)
        and 0.04 <= excess <= 1
    )


def attach_fixed_contrast(
    report: VerificationReport,
    query: FingerprintProfile,
    ref: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    if not _eligible(report, ref):
        return
    tasks = task_coverage(query)
    if not tasks["sufficient"] or tasks["behavior_completed"] != 6 or tasks["hard_completed"] != 4:
        return
    refs = _panel(candidates, ref)
    observed = (query, *(p for p in candidates if not coded(p)))
    if not _original_panel(refs, observed):
        return
    peers = _alternatives(query, ref, candidates)
    if len(peers) != RIVALS or _metered_tasks(query, [ref, *peers]) != 12:
        return
    rows = query.single_token
    if any(sum(rows[k].counts != p.single_token[k].counts for k in STANDARD) < 2 for p in refs):
        return
    check = contrast(rows, ref.single_token, [p.single_token for p in peers])
    if not check:
        return
    info = report.reference_info
    info["fixed_contrast"] = {**check, "same_samples": True, "original_verdict": report.verdict}
    report.verdict = "FAKE_SPOOFED"
    report.summary_zh = (
        "疑似同厂商直接替换。整批短答显著偏离声明。逐一去掉任意一道题后，剩余回答仍稳定偏向同一份其他参考。"
        "各次复核共用本批回答，无法确定实际型号，请用独立样本复核。"
    )
    report.summary_en = (
        "Possible direct substitution within the same provider. Short answers differ from the claim "
        "and still favor the same peer after any single omission. This reuses the same sample "
        "and cannot establish model identity. Confirm independently."
    )
    if "routing" in info.get("retest_detail", {}).get("reasons", []):
        report.summary_zh += " 原有稳定性提示仍需核对。"
        report.summary_en += " Stability concerns remain."
