"""Optional two-reference decision. All inputs are from the current run and signed counts."""

from __future__ import annotations

import math

from verityprobe.coded import CodedRow, align, coded, signed_version
from verityprobe.models import (
    EndpointConfig,
    FingerprintProfile,
    IdentificationDecision,
    IdentificationMatch,
)
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.providers import ReferenceSettingsError, reference_controls
from verityprobe.routing import Answers
from verityprobe.sibling import LIMIT, STANDARD, _direction, sibling_check
from verityprobe.stats import compare_hard_probe_profiles, compare_stylometry_profiles
from verityprobe.task_coverage import MIN_BEHAVIOR, task_coverage

# Descriptive veto under an equal mix of the two *empirical* references.
# It is not a calibrated confidence level or a routing fraction.
MIN_SEPARATION = 3.0


def pair_snapshot(snapshot: list[FingerprintProfile]) -> list[FingerprintProfile]:
    """Preserve the explicit, calibrated V2 comparison only for a verified V3 expansion.

    Ordinary verification and open-set identification always use the active
    library. Never pick a pair from a ranking or silently re-label V3 rows.
    """
    refs = [p for p in snapshot if coded(p)]
    if len(refs) != 12 or any(signed_version(p) != 3 for p in refs):
        return snapshot
    from verityprobe.library import BUNDLED, LibraryError, decode_release

    try:
        original = decode_release(BUNDLED.read_bytes())
    except (LibraryError, OSError):
        return snapshot
    lookup = {p.model_id: p for p in refs}
    if (
        original.version != 2
        or len(lookup) != len(refs)
        or len({p.model_id.casefold() for p in refs}) != 12
        or len({p.profile_id for p in refs}) != 12
        or any(p.source != "official" for p in refs)
        or any(sum(q.family == p.family for q in refs) != 4 for p in original.profiles)
        or any(
            p.model_id not in lookup or p.model_dump() != lookup[p.model_id].model_dump()
            for p in original.profiles
        )
    ):
        return snapshot
    return list(original.profiles)


def select_pair(
    endpoint: EndpointConfig, snapshot: list[FingerprintProfile]
) -> tuple[FingerprintProfile, FingerprintProfile]:
    """Fix the pair by transport before observing answers. Ignore the model alias."""
    provider = "openai" if endpoint.provider == "openai_compat" else endpoint.provider
    refs = [p for p in pair_snapshot(snapshot) if coded(p)]
    pair = sorted((p for p in refs if p.provider == provider), key=lambda p: p.model_id)
    versions = {
        row._release_version if isinstance(row, CodedRow) else None
        for p in refs
        for row in p.single_token.values()
    }
    if (
        len(pair) != 2
        or len(versions) != 1
        or None in versions
        or len({p.family for p in refs}) < 2
        or len({p.profile_id for p in refs}) != len(refs)
        or len({p.model_id.strip().casefold() for p in refs}) != len(refs)
        or pair[0].family == "unknown"
        or pair[0].family != pair[1].family
        or sum(p.family == pair[0].family for p in refs) != 2
        or pair[0].sampling_settings != pair[1].sampling_settings
        or any(
            not task_coverage(p)["sufficient"]
            or p.protocol_dna.mixed_backend_suspect
            or p.protocol_dna.constant_template_suspect
            or p.single_token.keys() != STANDARD
            for p in pair
        )
    ):
        raise ReferenceSettingsError(
            "该协议需要同一签名版本中两份设置相同且完整的标准档基准。请检查指纹库。"
        )
    for p in pair:
        reference_controls(endpoint, p)
    a, b = pair
    common = a.tokenizer.deltas.keys() & b.tokenizer.deltas.keys() & TOKENIZER_PAYLOADS.keys()
    if (
        not all(p.tokenizer.available for p in pair)
        or len(common) < 10
        or any(a.tokenizer.deltas[k] != b.tokenizer.deltas[k] for k in common)
        or sum(a.single_token[k].counts != b.single_token[k].counts for k in STANDARD) < 2
    ):
        raise ReferenceSettingsError("两份签名基准的分词计数不一致、证据不足或短答重复，无法比较。")
    return pair[0], pair[1]


def separation(query: Answers, near: Answers, far: Answers) -> float:
    """Measure directional evidence using signed counts only for the weights.

    For a symbol with counts a,b, (a-b)/(a+b) has mean zero under the
    empirical equal mixture. With n draws per side its variance contribution
    to the sum is (a-b)^2/(2*(a+b)). Unseen symbols contribute zero.
    Call only after checking equal sample sizes and complete panels.
    """
    score = []
    variance = []
    for pid in sorted(STANDARD):
        a, b, q = (panel[pid].counts for panel in (near, far, query))
        for word in sorted(a.keys() | b.keys()):
            x, y = a.get(word, 0), b.get(word, 0)
            score.append(q.get(word, 0) * (x - y) / (x + y))
            variance.append((x - y) ** 2 / (2 * (x + y)))
    total = math.fsum(variance)
    return math.fsum(score) / math.sqrt(total) if total else 0.0


def stable_direction(query: Answers, near: Answers, far: Answers, *, n: int = 10) -> bool:
    """Require the exact contrast to survive dropping each prompt in turn."""
    for omit in sorted(STANDARD):
        subset = {k: row for k, row in query.items() if k != omit}
        value, _ = _direction(subset, far, near, n)
        if value is None or not 0 <= value <= LIMIT:
            return False
    return True


def task_contrast(a: FingerprintProfile, b: FingerprintProfile) -> dict:
    """Describe distinct reference outcomes. Never treat a task score as an identity."""
    checks = (a.stylometry.checks, b.stylometry.checks)
    scorable = {"pass", "fail"}
    common = checks[0].keys() & checks[1].keys()
    behavior = sum({checks[0][k], checks[1][k]} == scorable for k in common)
    left, right = a.hard_probes, b.hard_probes
    hard = None
    if left.scoring_version == right.scoring_version:
        shared = (
            (left.results.keys() & right.results.keys())
            - left.excluded.keys()
            - right.excluded.keys()
        )
        hard = sum(left.results[k].score != right.results[k].score for k in shared)
    return {"distinct_behavior_checks": behavior, "distinct_hard_scores": hard}


def pair_candidate(
    query: FingerprintProfile,
    refs: list[FingerprintProfile],
    pair: tuple[FingerprintProfile, FingerprintProfile],
    ranks: list[IdentificationMatch],
    decision: IdentificationDecision,
    *,
    clean: bool,
) -> dict:
    """Keep the result separate from open-set identity. Only a veto can override a direction."""
    a, b = pair
    info = {
        "scope": "short_answers",
        "references": [a.model_id, b.model_id],
        "task_contrast": task_contrast(a, b),
        "candidate": None,
        "reason": "insufficient",
    }
    if not clean:
        return {**info, "reason": "unverified"}
    if (
        not ranks
        or len(ranks) != len(refs)
        or decision.reason
        not in {"distinct_candidate", "narrow_model_margin", "incomparable_family"}
    ):
        return info
    top = ranks[0]
    family = decision.family_hint if decision.level == "unknown" else decision.family
    if (
        not family
        or family != a.family
        or top.family != family
        or top.profile_id not in (a.profile_id, b.profile_id)
        or decision.model_id not in (None, top.model_id)
        or not top.compatible
        or top.reference_gap
        or top.sampling_mismatch
        or not 0.88 <= top.composite_similarity <= 1
        or top.permutation_p is None
        or not 0.05 <= top.permutation_p <= 1
        or top.answer_overlap is None
        or not 0.5 <= top.answer_overlap <= 1
        or any(r.conflicting_model_id or not r.sufficient_data for r in ranks)
        or any(r.compatible for r in ranks[1:])
        or {r.profile_id for r in ranks} != {p.profile_id for p in refs}
        or not task_coverage(query)["sufficient"]
    ):
        return info
    near, far = (a, b) if a.profile_id == top.profile_id else (b, a)
    for p in pair:
        style = compare_stylometry_profiles(query.stylometry, p.stylometry)
        hard = compare_hard_probe_profiles(query.hard_probes, p.hard_probes)
        if style["shared_tasks"] < MIN_BEHAVIOR or not hard["available"]:
            return info
    check = sibling_check(query, near, list(pair), unstable=False)
    if not check or check.get("reason") != "claim":
        detail = check.get("reason") if check else None
        return {**info, "reason": "direction", "direction_detail": detail}
    if not 0.05 <= check["toward_other_p"] <= 1:
        return {**info, "reason": "drift"}
    q, left, right = (
        query.single_token,
        align(near, query).single_token,
        align(far, query).single_token,
    )
    margin = separation(q, left, right)
    if not math.isfinite(margin) or margin < MIN_SEPARATION:
        return {**info, "reason": "weak_separation"}
    if not stable_direction(q, left, right):
        return {**info, "reason": "unstable"}
    return {**info, "reason": "supported", "candidate": near.model_id}


def pair_summary(info: dict, decision: IdentificationDecision) -> tuple[str, str]:
    """Explicitly separate a conditional result from the ordinary attribution."""
    a, b = info["references"]
    candidate = info["candidate"]
    reason = {
        "insufficient": ("有效证据不足或家族不符", "Insufficient evidence or family mismatch"),
        "direction": ("方向不明确或相互冲突", "Direction unclear or conflicting"),
        "drift": ("短答也向另一款偏移", "Short answers also shift toward the alternative"),
        "unverified": (
            "首位候选不在这两款中，或未通过一致性复核",
            "The leader is outside the pair or failed the consistency check",
        ),
        "weak_separation": ("难以排除两款混合", "Insufficient separation from a balanced mixture"),
        "unstable": ("去掉一道题后证据不足", "Evidence depends on a single prompt"),
    }
    if candidate:
        zh = f"仅在 {a} 和 {b} 中比较，短答候选为 {candidate}。长题可能走不同线路，仍可能有库外型号或混合路由。"
        en = f"Between {a} and {b}, the short-answer candidate is {candidate}. Longer tasks may use a different route. Other models and mixed routing remain possible."
    else:
        why_zh, why_en = reason[info["reason"]]
        if info["reason"] == "direction":
            why_zh, why_en = {
                "low_information": ("有效区分题目不足", "Too few informative prompts"),
                "unclear": ("没有稳定的单一方向", "No stable preference"),
                "both": ("两个方向均出现偏移", "Shifts in both directions"),
                "other": ("短答方向与综合排名不一致", "Short answers disagree with the ranking"),
                "tokenizer": ("共同分词计数不足或不一致", "Token counts are missing or disagree"),
                "repeated": ("样本重复或过于相似", "Samples are repeated or too similar"),
            }.get(info.get("direction_detail"), (why_zh, why_en))
        zh = f"仅比较 {a} 和 {b} 时仍不指定型号。{why_zh}。"
        en = f"No candidate for the pair {a} and {b}. {why_en}."
    contrast = info["task_contrast"]
    if candidate and contrast["distinct_hard_scores"] is not None:
        beh = contrast["distinct_behavior_checks"]
        hard = contrast["distinct_hard_scores"]
        zh += f" 两份基准中，行为检查结论相反的有 {beh} 项，难题分数不同的有 {hard} 项。"
        en += f" The references differ on {beh} pass/fail behavior checks and {hard} hard-task scores."
    return (
        zh + " 常规溯源结果为“" + decision.summary_zh + "”",
        en + " Standard attribution reports “" + decision.summary_en + "”",
    )
