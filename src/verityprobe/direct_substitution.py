"""Test a fixed declaration against one full standard scan, without inferring identity."""

from __future__ import annotations

import math

from verityprobe.coded import coded
from verityprobe.cross_provider import _original_panel
from verityprobe.directional_shift import _alternatives
from verityprobe.family_review import MAX_DISTANCE, MIN_GAP, _complete, _panel
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.probes.single_token import normalize_single_token_answer
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.sibling import STANDARD, tokenizer_agreement
from verityprobe.stats import jensen_shannon_divergence
from verityprobe.task_coverage import task_coverage
from verityprobe.within_provider import (
    _distance_gaps,
    _eligible,
    _metered_tasks,
    _records,
    _shift,
    _tail,
)

# The choice of the nearest peer must not enter the declaration test.
TESTS = ("overall_p", "choice_p", "other_p", "varying_p", "worst_deletion_p")


def _valid(stats: dict) -> bool:
    return all(type(stats.get(k)) in (int, float) and 0 < stats[k] <= 1 for k in TESTS)


def _lower_gap(gap: float, removed: int) -> float:
    """Each per-prompt difference in base-2 JS divergence is at most one."""
    n = len(STANDARD)
    return (n * gap - removed) / (n - removed)


def assess(
    claim: dict, peers: list[dict], *, varying_choices: int, varying_other: int
) -> dict | None:
    """Anonymous inputs only. Report a peer index for lookup, never the routed ID."""
    variations = (varying_choices, varying_other)
    if (
        len(peers) != 3
        or not all(type(n) is int and 2 <= n <= 9 for n in variations)
        or sum(variations) < 6
        or not all(
            _valid(s) and type(s.get("distance")) in (int, float) and 0 < s["distance"] <= 1
            for s in [claim, *peers]
        )
        or claim["overall_p"] > 0.001
        or max(claim[k] for k in TESTS[1:4]) > 0.01
    ):
        return None
    index, second, _ = sorted(range(3), key=lambda i: peers[i]["distance"])
    best = peers[index]["distance"]
    gap = claim["distance"] - best
    runner_gap = peers[second]["distance"] - best
    if best > MAX_DISTANCE or min(gap, runner_gap) <= 1e-12:
        return None

    # The claim must still lose by MIN_GAP even if the two most favorable
    # prompts are removed. The runner-up cannot take first place on one deletion.
    bound = _lower_gap(gap, 2)
    stable = _lower_gap(runner_gap, 1)
    strong = (
        bound >= MIN_GAP
        and stable > 1e-12
        and best * len(STANDARD) / (len(STANDARD) - 2) <= MAX_DISTANCE
        and max(claim[k] for k in TESTS[1:4]) <= 0.001
        and claim["worst_deletion_p"] <= 0.01
    )
    # A drifted peer can veto attribution without rescuing a strongly
    # contradicted claim. Only name a retest lead if exactly one peer qualifies.
    plausible = [
        i
        for i, peer in enumerate(peers)
        if peer["distance"] <= MAX_DISTANCE and min(peer[k] for k in TESTS[:4]) >= 0.01
    ]
    if not strong and plausible != [index]:
        return None
    return {
        "triggered": strong,
        "lead_index": index if plausible == [index] else None,
        "claim_distance": claim["distance"],
        "nearest_distance": best,
        "claim_gap_bound": bound,
        "runner_gap_bound": stable,
        "varying_prompts": sum(variations),
        **{k: claim[k] for k in TESTS},
    }


def _full_omissions(rows, claim, peer, varying: frozenset[str]) -> dict | None:
    """Use the same preselected peer throughout. No re-ranking after a deletion."""
    if len(varying) < 8 or min(len(g & varying) for g in (CHOICES, OTHER)) < 3:
        return None
    gaps = _distance_gaps(rows, claim, peer)
    if gaps is None:
        return None
    js, tv = gaps
    # Keep the full-screen group requirements. Test the effect of a deletion
    # on all 17 remaining answers rather than only the remaining 8 in its group.
    stats = _records(rows, claim)
    worst = max(_tail(stats, STANDARD - {k}) for k in STANDARD)
    minimum = (math.fsum(js.values()) - max(js.values())) / (len(STANDARD) - 1)
    if (
        not 0 < worst <= 0.01
        or not minimum > 1e-12
        or math.fsum(js[k] for k in varying) <= 1e-12
        or sum(tv.values()) <= 0
    ):
        return None
    return {"max_omission_p": worst, "min_omission_gap": minimum}


def _short_only(report, query, ref, candidates) -> None:
    """Limited long tasks can justify a targeted follow-up, never a substitution verdict."""
    info = report.reference_info
    tasks = task_coverage(query)
    if (
        report.mode != "registry"
        or report.verdict != "SUSPICIOUS_MODIFIED"
        or report.similarity_status != "measured"
        or info.get("library_version") != 3
        or info.get("model_id") != ref.model_id
        or info.get("profile_id") != ref.profile_id
        or info.get("sampling_mismatch") is not False
        or any(
            info.get(k)
            for k in (
                "direct_substitution",
                "boundary_recheck",
                "metering_review",
                "count_conflict",
                "claim_check",
                "short_contrast",
            )
        )
        or info.get("task_routing", {}).get("status") == "review"
        or not tasks["inventory_complete"]
        or not tasks["limited"]
        or min(tasks["hard_completed"], tasks["behavior_completed"]) < 1
        or query.source != "user"
        or query.provider == "mock"
        or coded(query)
        or not coded(ref)
        or not _complete(query, require_tasks=False)
        or any(
            normalize_single_token_answer(k, w) != w
            for k, r in query.single_token.items()
            for w in r.counts
        )
    ):
        return
    layer = next((s for s in report.layers if s.name == "single_token"), None)
    if not layer or not layer.available or layer.status != "fail":
        return
    short = layer.details
    p, excess = short.get("permutation_p"), short.get("excess_jsd")
    if (
        short.get("paired_answers") != 180
        or not short.get("sufficient_data")
        or short.get("template_suspect")
        or short.get("within_scan", {}).get("suspect")
        or short.get("reference_window", {}).get("suspect")
        or type(p) not in (float, int)
        or not 0 < p <= 0.001
        or type(excess) not in (float, int)
        or not 0.1 <= excess <= 1
    ):
        return
    refs = _panel(candidates, ref)
    observed = (query, *(p for p in candidates if not coded(p)))
    if not _original_panel(refs, observed):
        return
    peers = [p for p in candidates if p.family == ref.family and p is not ref]
    group = [ref, *peers]
    if (
        len(group) != 4
        or any(
            not coded(x)
            or x.provider != ref.provider
            or x.schema_version != query.schema_version
            or x.probe_pack_version != query.probe_pack_version
            or x.sampling_settings != query.sampling_settings
            or sum(
                z.model_id.strip().casefold() == x.model_id.strip().casefold() for z in candidates
            )
            != 1
            for x in group
        )
        or tokenizer_agreement(query, *group) != (12, 12)
    ):
        return
    result = _contrast(query, group, refs)
    if not result or not result["triggered"] or result["claim_gap_bound"] < MIN_GAP:
        return
    behavior_missing = max(0, tasks["behavior_required"] - tasks["behavior_completed"])
    hard_missing = max(0, tasks["hard_required"] - tasks["hard_completed"])
    truncated = tasks["behavior_truncated"] + sum(
        status == "truncated" for status in query.hard_probes.excluded.values()
    )
    info["short_contrast"] = {
        "behavior_missing": behavior_missing,
        "hard_missing": hard_missing,
        "truncated": truncated,
        "same_samples": True,
        "short_answers": 180,
        "claim_gap_bound": result["claim_gap_bound"],
        "hard_completed": tasks["hard_completed"],
        "behavior_completed": tasks["behavior_completed"],
    }
    report.summary_zh += " 180 条短答明显偏离声明，且任意去掉两题后仍更接近同厂商的另一份参考。长题不足，暂不判定直接替换。请补齐长题后独立核验。"
    report.summary_en += " The 180 short answers differ strongly from the claim and favor another reference even after any two omissions. Incomplete long tasks prevent a substitution decision. Verify independently with complete tasks."
    if behavior_missing or hard_missing:
        report.summary_zh += (
            f" 达到最低覆盖还缺 {behavior_missing} 道行为题、{hard_missing} 道难题。"
        )
        report.summary_en += f" Minimum coverage shortfall of {behavior_missing} behavior tasks and {hard_missing} hard tasks."
    if truncated:
        report.summary_zh += f" 有 {truncated} 道长题被截断，请核对输出上限。"
        report.summary_en += f" Check output limits for {truncated} truncated tasks."


def _evidence(
    query: FingerprintProfile, ref: FingerprintProfile, candidates: list[FingerprintProfile]
) -> dict | None:
    refs = _panel(candidates, ref)
    observed = (query, *(p for p in candidates if not coded(p)))
    if not _original_panel(refs, observed):
        return None
    peers = _alternatives(query, ref, candidates)
    group = [ref, *peers]
    count = _metered_tasks(query, group)
    if count is None:
        return None
    result = _contrast(query, group, refs)
    if not result:
        return None
    return {**result, "tokenizer_items": count, "hard_counts": 4}


def _contrast(query, group, refs) -> dict | None:
    ref, *peers = group
    rows = query.single_token
    if any(sum(rows[k].counts != p.single_token[k].counts for k in STANDARD) < 2 for p in refs):
        return None
    varying = frozenset(k for k in STANDARD if len(rows[k].counts) > 1)
    scores = []
    for p in group:
        stats = _shift(rows, p.single_token, varying)
        stats["distance"] = math.fsum(
            jensen_shannon_divergence(rows[k].counts, p.single_token[k].counts) for k in STANDARD
        ) / len(STANDARD)
        scores.append(stats)
    result = assess(
        scores[0],
        scores[1:],
        varying_choices=len(varying & CHOICES),
        varying_other=len(varying & OTHER),
    )
    if result is None:
        return None
    lead = result.pop("lead_index")
    return {
        **result,
        "retest_reference": peers[lead].model_id if lead is not None else None,
        "same_samples": True,
        "original_verdict": "SUSPICIOUS_MODIFIED",
    }


def attach_direct_substitution(
    report: VerificationReport,
    query: FingerprintProfile,
    ref: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    """Add a direct substitution check after ordinary signed verification."""
    info = report.reference_info
    if report.verdict != "SUSPICIOUS_MODIFIED" or report.mode != "registry":
        return
    if not task_coverage(query)["sufficient"]:
        _short_only(report, query, ref, candidates)
        return
    layer = next((s for s in report.layers if s.name == "single_token"), None)
    if (
        not _eligible(report, layer)
        or info.get("direct_substitution")
        or info.get("broad_shift")
        or info.get("within_provider", {}).get("triggered")
        or info.get("model_id") != ref.model_id
        or info.get("profile_id") != ref.profile_id
        or not coded(ref)
    ):
        return
    check = _evidence(query, ref, candidates)
    if not check:
        return
    info["direct_substitution"] = check
    if (
        not check["triggered"]
        and check["retest_reference"]
        and check["tokenizer_items"] == 12
        and not layer.details.get("routing", {}).get("suspect")
        and "routing" not in info.get("retest_detail", {}).get("reasons", [])
        and task_coverage(query)["behavior_completed"] == 6
    ):
        lead = next(p for p in candidates if p.model_id == check["retest_reference"])
        varying = frozenset(k for k in STANDARD if len(query.single_token[k].counts) > 1)
        verified = _full_omissions(query.single_token, ref.single_token, lead.single_token, varying)
        if verified:
            check["full_omissions"] = verified
            check["triggered"] = True
            report.verdict = "FAKE_SPOOFED"
            report.summary_zh = (
                "疑似同厂商直接替换。两组短答都与声明不符。每次去掉一道题后，剩余 17 题整体仍偏离声明，"
                "同一份其他参考仍更接近这批回答。单个题组的结果可能受个别题目影响。"
                "复用同一批样本，无法确认实际型号，请用独立样本复核。"
            )
            report.summary_en = (
                "Possible direct substitution within the same provider. Both groups differ from the claim. "
                "After any one omission the remaining 17 prompts still differ overall and favor the same peer. "
                "Individual groups may be sensitive to a prompt. This reuses one sample. Verify independently."
            )
    elif check["triggered"]:
        report.verdict = "FAKE_SPOOFED"
        count = check["tokenizer_items"]
        report.summary_zh = (
            "疑似同厂商直接替换。两组短答逐一去题后仍与声明明显不符。"
            "即使去掉任意两题，另一份同厂商参考在全卷上仍明显更近。"
            f"已核对 {count}/12 项分词增量和 4 道难题的输入计数。"
            "复用本次样本，不能证明所有请求都被替换，也不能确定实际型号。"
        )
        report.summary_en = (
            "Possible direct substitution within the same provider. Both short-answer groups "
            "differ from the claim after any single omission. A peer remains substantially "
            f"closer overall after any two omissions. Checked {count}/12 tokenizer deltas and "
            "four hard-task input counts. One sample cannot establish the routed model or "
            "prove every request was substituted."
        )
        # Preserve diagnostics independently of the change to the final verdict.
        reasons = info.get("retest_detail", {}).get("reasons", [])
        if "routing" in reasons:
            report.summary_zh += " 原有稳定性提示仍需核对，请另取独立样本确认。"
            report.summary_en += " Stability concerns remain. Confirm with an independent scan."
    if lead := check["retest_reference"]:
        report.summary_zh += f" 短答最接近 {lead}，仅供选择复测对象。"
        report.summary_en += f" The nearest short-answer reference, {lead}, is only a retest lead."
