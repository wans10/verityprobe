"""Choose a follow-up comparison from the signed panel. Never change a verdict."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

from verityprobe.coded import coded
from verityprobe.cross_provider import _original_panel
from verityprobe.directional_shift import _alternatives
from verityprobe.family_review import MAX_DISTANCE, _panel
from verityprobe.fixed_contrast import _peer_tails
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD, tokenizer_agreement
from verityprobe.stats import jensen_shannon_divergence
from verityprobe.task_coverage import task_coverage
from verityprobe.within_provider import _records, _tail


@dataclass(frozen=True)
class Comparison:
    distance: float
    overall_p: float
    varying_p: float


def comparisons(rows: Answers, refs: list[Answers]) -> tuple[Comparison, ...]:
    """Use the same symbol alignment and complete standard panel for every reference."""
    varied = frozenset(k for k in STANDARD if len(rows[k].counts) > 1)
    result = []
    for ref in refs:
        records = _records(rows, ref)
        distance = math.fsum(
            jensen_shannon_divergence(rows[k].counts, ref[k].counts) for k in STANDARD
        ) / len(STANDARD)
        result.append(Comparison(distance, _tail(records, STANDARD), _tail(records, varied)))
    return tuple(result)


def review_index(panel: tuple[Comparison, ...], claim: int) -> int | None:
    """Return a panel position for review only. Equal to claim means unresolved drift."""
    if (
        type(claim) is not int
        or claim not in range(4)
        or len(panel) != 4
        or not all(
            type(x) in (float, int) and 0 < x <= 1
            for item in panel
            for x in (item.distance, item.overall_p, item.varying_p)
        )
        or panel[claim].overall_p > 0.0025
        or panel[claim].varying_p > 0.01
    ):
        return None
    first, second, *_ = sorted(range(4), key=lambda j: panel[j].distance)
    if panel[second].distance - panel[first].distance <= 1e-12:
        return None
    if first == claim:
        return first
    best = panel[first]
    if best.distance > MAX_DISTANCE or best.overall_p < 0.01:
        return None
    return first


def stable_lead(rows: Answers, refs: list[Answers], winner: int) -> float | None:
    """Minimum mean JS advantage over every rival after removing any two prompts.

    Removing the two largest positive contributions is the worst case for
    each pair. Also veto implausibly close copies of the preferred reference.
    """
    if type(winner) is not int or winner not in range(4) or len(refs) != 4:
        return None
    leader = refs[winner]
    lower = _peer_tails(rows, leader)[1]
    if type(lower) not in (float, int) or not 0.01 <= lower <= 1:
        return None
    near = {k: jensen_shannon_divergence(rows[k].counts, leader[k].counts) for k in STANDARD}
    worst = 1.0
    for index, ref in enumerate(refs):
        if index == winner:
            continue
        gaps = sorted(
            jensen_shannon_divergence(rows[k].counts, ref[k].counts) - near[k] for k in STANDARD
        )
        if not all(math.isfinite(g) for g in gaps):
            return None
        margin = math.fsum(gaps[:-2]) / (len(STANDARD) - 2)
        if margin <= 1e-12:
            return None
        worst = min(worst, margin)
    return worst


def omission_counts(rows: Answers, refs: list[Answers], winner: int) -> tuple[int, int] | None:
    """Count ties and reversals once per deletion, not once per losing rival.

    Index zero is the fixed claim. Never choose a new peer after a deletion.
    When the winner is the claim, every change also affects the claim.
    """
    if type(winner) is not int or winner not in range(4) or len(refs) != 4:
        return None
    if rows.keys() != STANDARD or any(r.keys() != STANDARD for r in refs):
        return None
    lower = _peer_tails(rows, refs[winner])[1]
    if type(lower) not in (int, float) or not 0.01 <= lower <= 1:
        return None
    keys = sorted(STANDARD)
    distances = [
        {k: jensen_shannon_divergence(rows[k].counts, r[k].counts) for k in keys} for r in refs
    ]
    if any(not 0 <= d <= 1 for values in distances for d in values.values()):
        return None
    gaps = {
        j: {k: distances[j][k] - distances[winner][k] for k in keys}
        for j in range(4)
        if j != winner
    }
    if any(math.fsum(row.values()) / len(keys) <= 1e-12 for row in gaps.values()):
        return None
    changed = claim_changed = 0
    for pair in combinations(keys, 2):
        lost = {
            j
            for j, row in gaps.items()
            if math.fsum(row[k] for k in keys if k not in pair) / (len(keys) - 2) <= 1e-12
        }
        if lost:
            changed += 1
            claim_changed += int(winner == 0 or 0 in lost)
    return changed, claim_changed


def _explain_omissions(report, rows, tables, first):
    counts = omission_counts(rows, tables, first)
    if not counts or not counts[0]:
        return
    changes, claim_changes = counts
    checks = math.comb(len(STANDARD), 2)
    report.reference_info["retest_omissions"] = {
        "same_samples": True,
        "checks": checks,
        "lead_changes": changes,
        "claim_comparison_changes": claim_changes,
        "claim_nearest": first == 0,
    }
    report.summary_zh += (
        f" 逐次去掉两道短答题，{checks} 种组合中有 {changes} 种让原来最近的参考失去单独领先。"
        "本批无法稳定指定复测型号，建议使用相同设置另取样本。"
    )
    report.summary_en += (
        f" The closest reference lost its sole lead in {changes} of {checks} two-prompt omissions."
        " Repeat with fresh samples and the same settings before choosing a comparison model."
    )


def attach_retest_contrast(
    report: VerificationReport,
    query: FingerprintProfile,
    ref: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    """Annotate an unresolved direct check after all other verdict rules finish."""
    info = report.reference_info
    if (
        report.mode != "registry"
        or report.similarity_status != "measured"
        or report.verdict != "SUSPICIOUS_MODIFIED"
        or not info.get("direct_check")
        or info.get("library_version") != 3
        or info.get("matched_settings") is not True
        or info.get("sampling_mismatch") is not False
        or not coded(ref)
        or coded(query)
        or info.get("profile_id") != ref.profile_id
        or info.get("model_id") != ref.model_id
        or info.get("task_routing", {}).get("status") == "review"
        or info.get("direct_substitution", {}).get("retest_reference")
        or any(
            info.get(k)
            for k in (
                "retest_contrast",
                "retest_omissions",
                "metering_review",
                "count_conflict",
                "claim_check",
                "boundary_recheck",
                "short_contrast",
                "directional_shift",
                "fixed_contrast",
                "sibling_retest",
                "broad_shift",
            )
        )
    ):
        return
    layer = next((v for v in report.layers if v.name == "single_token"), None)
    if not layer or not layer.available:
        return
    short = layer.details
    tasks = task_coverage(query)
    if (
        not short.get("sufficient_data")
        or short.get("paired_answers") != 180
        or short.get("template_suspect")
        or short.get("within_scan", {}).get("suspect")
        or short.get("reference_window", {}).get("suspect")
        or not tasks["sufficient"]
        or tasks["behavior_completed"] != 6
        or tasks["hard_completed"] != 4
    ):
        return
    refs = _panel(candidates, ref)
    if not _original_panel(refs, (query, *(p for p in candidates if not coded(p)))):
        return
    peers = _alternatives(query, ref, candidates)
    group = [ref, *peers]
    if len(peers) != 3 or tokenizer_agreement(query, *group) != (12, 12):
        return
    rows = query.single_token
    if any(sum(rows[k].counts != r.single_token[k].counts for k in STANDARD) < 2 for r in group):
        return
    tables = [p.single_token for p in group]
    panel = comparisons(rows, tables)
    first = review_index(panel, 0)
    if first is None:
        return
    closest = group[first]
    margin = stable_lead(rows, tables, first)
    if margin is None:
        _explain_omissions(report, rows, tables, first)
        return
    info["retest_contrast"] = {
        "same_samples": True,
        "min_two_omission_gap": margin,
        "claim_nearest": first == 0,
        "reference": closest.model_id,
        "claim_distance": panel[0].distance,
        "nearest_distance": panel[first].distance,
        "overall_p": panel[0].overall_p,
        "varying_p": panel[0].varying_p,
        "nearest_p": panel[first].overall_p,
    }
    if not first:
        report.summary_zh += " 短答有明显偏差，但同厂商四份参考中，声明型号仍最接近。请先核对版本、提示词与渠道设置，再用新样本复测。"
        report.summary_en += " Short answers differ, yet the claim is still the closest of the four references. Check version, system instructions and endpoint settings, then retest independently."
    else:
        report.summary_zh += f" 短答有明显偏差。去掉任意两题后，最近的参考仍相同。建议优先用新样本与 {closest.model_id} 对照。这只是复测线索，共用本批回答，不能确认实际型号。"
        report.summary_en += f" Short answers differ. The same reference remains closest after any two omissions. Prioritize {closest.model_id} for a fresh comparison. This lead reuses the same sample and cannot establish identity."
