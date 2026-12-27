"""Escalate a signed, corroborated cross-family conflict to a retest only."""

from __future__ import annotations

import math
from collections import Counter

from verityprobe.coded import align, coded, signed_version, valid_output_controls
from verityprobe.config import FAMILY_LABELS
from verityprobe.count_conflict import count_conflict
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.probe_quality import consistent_row
from verityprobe.routing import recorded_decoding
from verityprobe.sibling import STANDARD
from verityprobe.stats import jensen_shannon_divergence, sampling_settings_differ
from verityprobe.task_coverage import task_coverage

# Descriptive distances, not probabilities. The only possible action is a retest.
MAX_DISTANCE = 0.15
MIN_GAP = 0.06


def _complete(p: FingerprintProfile, *, require_tasks: bool = True) -> bool:
    return (
        p.depth == "standard"
        and not p.protocol_dna.constant_template_suspect
        and not p.protocol_dna.mixed_backend_suspect
        and recorded_decoding(p.sampling_settings)
        and valid_output_controls(p.sampling_settings)
        and (not require_tasks or task_coverage(p)["sufficient"])
        and p.single_token.keys() == STANDARD
        and all(
            consistent_row(k, r)
            and r.total_trials == 10
            and not r.error_count
            and sum(r.counts.values()) == 10
            for k, r in p.single_token.items()
        )
    )


def _short_lead(
    query: FingerprintProfile, refs: list[FingerprintProfile], *, by_model: bool = False
) -> tuple[str, float, float] | None:
    """Choose using answers alone, before checking the count evidence or settings."""
    ids = sorted(STANDARD)
    rows = []
    for p in refs:
        other = align(p, query).single_token
        if sum(other[k].counts != query.single_token[k].counts for k in ids) < 2:
            return None
        distances = [
            jensen_shannon_divergence(query.single_token[k].counts, other[k].counts) for k in ids
        ]
        rows.append((p.profile_id if by_model else p.family, distances))
    # Ties between groups are rejected by the margin check.
    totals = [math.fsum(d) for _, d in rows]
    leader = min(range(len(rows)), key=lambda i: totals[i])
    family = rows[leader][0]
    distance = totals[leader] / len(ids)
    if not math.isfinite(distance) or distance > MAX_DISTANCE:
        return None
    # When ranking families, re-select their best reference after each deletion.
    margins = []
    for i in range(len(ids)):
        reduced = [
            (f, (s - ds[i]) / (len(ids) - 1)) for (f, ds), s in zip(rows, totals, strict=True)
        ]
        own = min(d for f, d in reduced if f == family)
        rival = min(d for f, d in reduced if f != family)
        margins.append(rival - own)
    gap = min(margins)
    return (family, distance, gap) if math.isfinite(gap) and gap >= MIN_GAP else None


def _panel(
    candidates: list[FingerprintProfile], claim: FingerprintProfile
) -> list[FingerprintProfile]:
    refs = [p for p in candidates if coded(p)]
    families = Counter(p.family for p in refs)
    version = signed_version(claim)
    size = {2: 2, 3: 4}.get(version)
    if (
        size is None
        or len(families) != 3
        or set(families.values()) != {size}
        or len({p.profile_id for p in refs}) != len(refs)
        or not any(p is claim for p in refs)
        or any(not _complete(p) for p in refs)
        or any(signed_version(ref) != version for ref in refs)
    ):
        return []
    return refs


def _review_panel(
    report: VerificationReport,
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> list[FingerprintProfile]:
    """Shared short-answer, sampling and quality vetoes for registry reviews."""
    info = report.reference_info
    evidence = info.get("count_conflict")
    if (
        report.mode != "registry"
        or report.similarity_status != "sampling_mismatch"
        or info.get("sampling_mismatch") is not True
        or not sampling_settings_differ(query.sampling_settings, claim.sampling_settings)
        or not evidence
        or evidence.get("library_version") not in (2, 3)
        or info.get("library_version") != evidence.get("library_version")
        or info.get("task_routing", {}).get("status") == "review"
        or coded(query)
        or not _complete(query)
    ):
        return []
    layer = next((s for s in report.layers if s.name == "single_token"), None)
    if not layer or layer.status != "fail":
        return []
    short = layer.details
    p, excess = short.get("permutation_p"), short.get("excess_jsd")
    if (
        not short.get("sufficient_data")
        or short.get("paired_answers") != 180
        or short.get("within_scan", {}).get("suspect")
        or short.get("reference_window", {}).get("suspect")
        or short.get("template_suspect")
        or type(p) not in (int, float)
        or not 0 < p <= 0.002
        or type(excess) not in (int, float)
        or not 0.06 <= excess <= 1
    ):
        return []
    return _panel(candidates, claim)


def attach_family_review(
    report: VerificationReport,
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    """Follow attach_count_conflict in registry verification only.

    Keep the mismatch, original verdict, abstention and null similarity. Neither
    the protocol nor the requested name participates in short-answer ranking.
    """
    if report.verdict != "INCONCLUSIVE":
        return
    info = report.reference_info
    evidence = info.get("count_conflict", {})
    refs = _review_panel(report, query, claim, candidates)
    if not refs:
        return
    lead = _short_lead(query, refs)
    if lead is None:
        return
    family, distance, gap = lead
    if (
        family == claim.family
        or family != evidence.get("matched_family")
        or any(p.sampling_settings != query.sampling_settings for p in refs if p.family == family)
    ):
        return
    info["family_review"] = {
        "original_verdict": report.verdict,
        "matched_family": family,
        "stable_prompts": len(STANDARD),
        "distance": round(distance, 4),
        "minimum_gap": round(gap, 4),
        "same_samples": True,
    }
    report.verdict = "SUSPICIOUS_MODIFIED"
    report.composite_similarity = None
    label = FAMILY_LABELS[family]
    report.summary_zh += (
        f" 建议优先复测。逐一去掉任意一道短答题，剩余回答仍更接近 {label['zh']}，"
        "与分词提示一致。请核对协议转换和网关计量，不能据此确认换模或指定型号。"
    )
    report.summary_en += (
        f" Prioritize a retest. Short answers favor {label['en']} after dropping each prompt in turn, "
        "in line with the token counts. Check protocol conversion and metering. "
        "This cannot establish substitution or identify a model."
    )


def metering_review(
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
    short: dict,
) -> dict | None:
    """Test disagreement only after the verdict loses its support without metering.

    Withholding a strong warning on conflicting evidence does not need a
    complete long-task panel. Missing tasks can never produce a clean result.
    """
    if (
        query.sampling_settings != claim.sampling_settings
        or not _complete(query, require_tasks=False)
        or not short.get("sufficient_data")
        or short.get("paired_answers") != 180
        or short.get("template_suspect")
        or short.get("within_scan", {}).get("suspect")
        or short.get("reference_window", {}).get("suspect")
    ):
        return None
    counts = count_conflict(query, claim, candidates)
    if not counts or counts.get("library_version") not in (2, 3):
        return None
    refs = _panel(candidates, claim)
    if not refs:
        return None
    # Here the declaration must beat every rival, even its own sibling.
    lead = _short_lead(query, refs, by_model=True)
    if not lead or lead[0] != claim.profile_id:
        return None
    return {
        "original_verdict": "FAKE_SPOOFED",
        "count_family": counts["matched_family"],
        "stable_prompts": len(STANDARD),
        "distance": round(lead[1], 4),
        "minimum_gap": round(lead[2], 4),
        "same_samples": True,
    }
