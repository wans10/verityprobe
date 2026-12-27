"""Corroborate a V3 family retest with two disjoint groups of questions.

Only a screening decision can change. Data from incompatible settings remain
unscored. Distances and deletion checks have no probability interpretation.
"""

from __future__ import annotations

import math

from verityprobe.coded import align, coded
from verityprobe.config import FAMILY_LABELS
from verityprobe.family_review import MAX_DISTANCE, MIN_GAP, _panel, _review_panel
from verityprobe.library import BUNDLED, LibraryError, decode_release
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.prompt_shift import CHOICES, OTHER, _usable
from verityprobe.sibling import STANDARD
from verityprobe.stats import jensen_shannon_divergence
from verityprobe.task_coverage import task_coverage

V3 = BUNDLED.with_name("library-expanded-v1.json")


def _original_panel(
    refs: list[FingerprintProfile], observations: tuple[FingerprintProfile, ...] = ()
) -> bool:
    """Bind the stronger decision to all twelve unmodified signed references."""
    if len(refs) != 12:
        return False
    try:
        bundle = decode_release(V3.read_bytes())
    except (OSError, LibraryError):
        return False
    # Registry verification aligns signed codes with words already observed
    # in the query and personal profiles. Apply that same join to a fresh
    # verified copy, without trusting the caller's stored digest.
    expected = {p.profile_id: align(p, *observations) for p in bundle.profiles}
    return (
        bundle.version == 3
        and len(expected) == 12
        and {p.profile_id for p in refs} == expected.keys()
        and all(expected[p.profile_id].model_dump() == p.model_dump() for p in refs)
    )


def _group_margins(
    distances: list[tuple[str, dict[str, float]]],
    family: str,
    keys: frozenset[str],
    varying: frozenset[str],
    *,
    threshold: float = MIN_GAP,
) -> tuple[float, float, float] | None:
    """Re-select the nearest reference on each side after every deletion."""
    active = keys & varying
    if len(keys) != 9 or len(active) < 2:
        return None

    def gap(group: frozenset[str]) -> float:
        means = [(f, math.fsum(d[k] for k in group) / len(group)) for f, d in distances]
        return min(v for f, v in means if f != family) - min(v for f, v in means if f == family)

    full = gap(keys)
    dropped = min(gap(keys - {k}) for k in keys)
    variable = gap(active)
    if full >= threshold and dropped > 1e-12 and variable > 1e-12:
        return full, dropped, variable
    return None


def _corroboration(
    query: FingerprintProfile, refs: list[FingerprintProfile], family: str
) -> dict | None:
    if (
        not _usable(query)
        or query.tokenizer.deltas.keys() != TOKENIZER_PAYLOADS.keys()
        or len(query.tokenizer.deltas) != 12
    ):
        return None
    varying = frozenset(k for k in STANDARD if len(query.single_token[k].counts) > 1)
    if len(varying) < 6:
        return None
    distances = []
    for p in refs:
        rows = p.single_token
        distances.append(
            (
                p.family,
                {
                    k: jensen_shannon_divergence(query.single_token[k].counts, rows[k].counts)
                    for k in STANDARD
                },
            )
        )
    a = _group_margins(distances, family, CHOICES, varying)
    b = _group_margins(distances, family, OTHER, varying)
    if a is None or b is None:
        return None
    return {
        "choice_gap": a[0],
        "other_gap": b[0],
        "minimum_drop_gap": min(a[1], b[1]),
        "minimum_varying_gap": min(a[2], b[2]),
        "varying_prompts": len(varying),
    }


def _attach_global_screen(
    report: VerificationReport,
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    """Run immediately after family_review on the same internal evidence."""
    info = report.reference_info
    review = info.get("family_review")
    if (
        not review
        or report.mode != "registry"
        or report.verdict != "SUSPICIOUS_MODIFIED"
        or review.get("original_verdict") != "INCONCLUSIVE"
        or report.similarity_status != "sampling_mismatch"
        or info.get("library_version") != 3
        or info.get("matched_settings")
        or info.get("metering_review")
        or query.sampling_settings.get("supports_temperature") is not False
        or claim.sampling_settings.get("supports_temperature") is not False
        or {
            query.sampling_settings.get("reasoning_effort"),
            claim.sampling_settings.get("reasoning_effort"),
        }
        != {None, "low"}
    ):
        return
    counts = info.get("count_conflict", {})
    family = review.get("matched_family")
    if (
        counts.get("matched_family") != family
        or counts.get("common") != 12
        or counts.get("matching_references") != 4
        or counts.get("library_version") != 3
        or family == claim.family
        or family not in FAMILY_LABELS
    ):
        return
    refs = _panel(candidates, claim)
    observed = (query, *(p for p in candidates if not coded(p)))
    if not _original_panel(refs, observed):
        return
    support = _corroboration(query, refs, family)
    if not support:
        return
    info["cross_provider"] = {
        **support,
        "original_verdict": report.verdict,
        "same_samples": True,
        "matched_family": family,
    }
    # Preserve sampling_mismatch, null similarity, zero confidence, unknown ID and layers.
    report.verdict = "FAKE_SPOOFED"
    label = FAMILY_LABELS[family]
    report.summary_zh = (
        "疑似跨厂商换模。数字与选择题、其余短答分别复核，逐一去掉任意一题或排除全部回答相同的题目后，"
        f"两组仍更接近 {label['zh']}，12 项分词增量也与该厂商四份参考完全相符。"
        "两端推理设置不同，相似度不可比。复核沿用同批回答，无法确认实际型号。"
        "请核对协议转换和网关计量，再用一致设置独立复测。"
    )
    report.summary_en = (
        "Possible cross-provider substitution. The choice and number group and the remaining prompts "
        f"both favor {label['en']} after dropping any one prompt or all unanimous prompts. "
        "All 12 token deltas match all four references from that provider. "
        "Reasoning settings differ, so similarity is unavailable. This reuses the same responses "
        "and cannot establish identity. Check protocol conversion and metering, then retest "
        "independently with matched settings."
    )


def _claim_margins(
    rows: list[tuple[str, dict[str, float]]],
    family: str,
    declared: str,
    varying: frozenset[str],
) -> tuple[float, float, float] | None:
    """Test the claim against the count-supported family. A third family can veto.

    The 0.06 cutoff applies to separation from the whole declared family.
    Both competitors remain in every tie and direction check.
    """
    if len(varying) < 6 or family == declared:
        return None
    pair = [r for r in rows if r[0] in (family, declared)]
    if len(rows) != 12 or len(pair) != 8 or sum(f == family for f, _ in pair) != 4:
        return None
    gaps = []
    for group in (CHOICES, OTHER):
        contrast = _group_margins(pair, family, group, varying)
        stable = _group_margins(rows, family, group, varying, threshold=1e-12)
        if not contrast or not stable:
            return None
        gaps.append(contrast[0])

    # Require the same direction on the whole set and each leave-one-out
    # panel. A reference may cease to be the nearest when a prompt is removed.
    def gap(keys):
        scores = [(f, math.fsum(d[k] for k in keys) / len(keys)) for f, d in rows]
        return min(v for f, v in scores if f != family) - min(v for f, v in scores if f == family)

    least = min(gap(STANDARD), gap(varying), min(gap(STANDARD - {k}) for k in STANDARD))
    return (gaps[0], gaps[1], least) if least > 1e-12 else None


def _against_claim(
    query: FingerprintProfile, refs: list[FingerprintProfile], family: str, declared: str
) -> dict | None:
    """Use both JS divergence and total variation on the very same histograms."""
    varying = frozenset(k for k in STANDARD if len(query.single_token[k].counts) > 1)
    js, tv = [], []
    for p in refs:
        if sum(p.single_token[k].counts != query.single_token[k].counts for k in STANDARD) < 2:
            return None
        a, b = {}, {}
        for k in STANDARD:
            left, right = query.single_token[k].counts, p.single_token[k].counts
            a[k] = jensen_shannon_divergence(left, right)
            # Each side has exactly ten valid trials after the shared checks.
            b[k] = (
                sum(abs(left.get(w, 0) - right.get(w, 0)) for w in left.keys() | right.keys()) / 20
            )
        js.append((p.family, a))
        tv.append((p.family, b))
    nearest = min(math.fsum(row.values()) / len(STANDARD) for f, row in js if f == family)
    if nearest > MAX_DISTANCE:
        return None
    j = _claim_margins(js, family, declared, varying)
    t = _claim_margins(tv, family, declared, varying)
    if not j or not t:
        return None
    return {
        "choice_js_gap": j[0],
        "other_js_gap": j[1],
        "choice_tv_gap": t[0],
        "other_tv_gap": t[1],
        "minimum_js_lead": j[2],
        "minimum_tv_lead": t[2],
        "varying_prompts": len(varying),
    }


def attach_cross_provider(
    report: VerificationReport,
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    """Preserve the all-family screen, then check a declaration without assigning identity."""
    _attach_global_screen(report, query, claim, candidates)
    info = report.reference_info
    counts = info.get("count_conflict", {})
    family = counts.get("matched_family")
    if (
        report.mode != "registry"
        or report.verdict not in ("SUSPICIOUS_MODIFIED", "INCONCLUSIVE")
        or (report.verdict == "SUSPICIOUS_MODIFIED" and not info.get("family_review"))
        or report.similarity_status != "sampling_mismatch"
        or info.get("library_version") != 3
        or counts.get("library_version") != 3
        or info.get("matched_settings")
        or info.get("metering_review")
        or family not in FAMILY_LABELS
        or family == claim.family
        or not report.identification
        or report.identification.level != "unknown"
        or report.identification.model_id is not None
        or report.confidence != 0
    ):
        return

    def defer(reason: str, zh: str, en: str) -> None:
        info["claim_check"] = {
            "reason": reason,
            "original_verdict": report.verdict,
            "same_samples": True,
        }
        report.summary_zh += " " + zh
        report.summary_en += " " + en

    if not task_coverage(query)["sufficient"]:
        defer(
            "tasks",
            "长题证据不足。请检查行为题和难题是否完整，再采集新样本。",
            "Long-task evidence is incomplete. Check behavior and hard-task completion before a fresh scan.",
        )
        return
    if counts.get("common") != 12 or counts.get("matching_references") != 4:
        defer(
            "counts",
            "跨厂商复核需要全部 12 项分词增量与四份参考一致。请核对网关用量字段。",
            "This check needs all 12 token deltas to agree with four references. Check gateway usage reporting.",
        )
        return
    refs = _review_panel(report, query, claim, candidates)
    observed = (query, *(p for p in candidates if not coded(p)))
    if (
        not _original_panel(refs, observed)
        or not _usable(query)
        or query.tokenizer.deltas.keys() != TOKENIZER_PAYLOADS.keys()
    ):
        return
    if (
        query.sampling_settings.get("supports_temperature") is not False
        or claim.sampling_settings.get("supports_temperature") is not False
        or {
            query.sampling_settings.get("reasoning_effort"),
            claim.sampling_settings.get("reasoning_effort"),
        }
        != {None, "low"}
        or any(q.sampling_settings != query.sampling_settings for q in refs if q.family == family)
    ):
        defer(
            "settings",
            "无法复用该渠道的采样设置。请核对协议、推理强度和输出限制。",
            "The recorded channel settings are incompatible. Check the protocol, reasoning effort and output limits.",
        )
        return
    support = _against_claim(query, refs, family, claim.family)
    if not support:
        defer(
            "insufficient_support",
            "两组短答未能稳定排除声明厂商。请检查缓存并用新样本复测。",
            "The two short-answer groups do not consistently rule out the claim. Check caching and repeat with fresh samples.",
        )
        return
    info["claim_check"] = {
        **support,
        "original_verdict": report.verdict,
        "same_samples": True,
        "reason": "claim_conflict",
    }
    report.verdict = "FAKE_SPOOFED"
    report.composite_similarity = None
    report.summary_zh = (
        "疑似跨厂商换模。两组短答分别用两种距离复核，均明显偏离声明厂商的全部四份参考。"
        "12 项分词增量与另一厂商的四份参考一致。推理设置不同，相似度不可比。"
        "复核沿用同一批回答，不能确定实际厂商或型号。请核对网关计量和协议转换，对齐设置后独立复测。"
    )
    report.summary_en = (
        "Possible cross-provider substitution. Two distance measures on each prompt group "
        "disfavor all four references from the declared provider. All 12 token deltas agree with "
        "four references from another provider. Reasoning settings differ. Similarity is unavailable. "
        "These checks reuse one sample and cannot identify the provider or model. Check gateway "
        "metering and protocol conversion, then retest independently with matched settings."
    )
