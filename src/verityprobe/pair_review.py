"""Surface disagreement across existing signed-pair diagnostics without changing attribution."""

from __future__ import annotations

from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.sibling import tokenizer_agreement


def _outcome_counts(pair: dict, routing: dict) -> tuple[int, int]:
    """Only compare scored tasks from the exact pair in the short-answer result."""
    if (
        routing.get("reference") != pair["candidate"]
        or routing.get("alternative") not in pair["references"]
        or routing.get("alternative") == pair["candidate"]
        or routing.get("tokenizer_aligned") is not True
        or routing.get("reason") == "incomparable"
    ):
        return 0, 0
    matching = opposite = 0
    for group in ("behavior", "hard"):
        item = routing.get(group, {})
        # A shifted template can explain the score difference. The existing
        # routing warning handles this separately without inferring a direction.
        counts = item.get("counts", {})
        if counts.get("shift") or counts.get("context") or "metadata" in item.get("signals", []):
            continue
        votes = item.get("outcomes")
        if not votes:
            continue
        near, far, distinct = (votes.get(k) for k in ("matching", "opposite", "distinct"))
        if all(
            type(v) is int and v >= 0 for v in (near, far, distinct)
        ) and near + far <= distinct <= item.get("completed", 0):
            matching += near
            opposite += far
    return matching, opposite


def attach_pair_review(report: VerificationReport) -> None:
    """Only emit a review when evidence actually disagrees. Missing data never votes."""
    info = report.reference_info
    pair = info.get("signed_pair")
    if (
        report.mode != "identify"
        or info.get("library_version") != 2
        or "pair_review" in info
        or not pair
        or pair.get("reason") != "supported"
        or not pair.get("candidate")
        or len(pair.get("references", ())) != 2
        or pair["candidate"] not in pair["references"]
    ):
        return

    near, far = _outcome_counts(pair, info.get("task_routing") or {})
    usage = info.get("reasoning_check") or {}
    divergent = usage.get("status") == "divergent"
    # A single unopposed weak clue is already described in the task report.
    # Do not promote it to a conflict, or count a single reasoning review twice.
    if not divergent and (not far or (far == 1 and not near)):
        return

    zh, en = [], []
    if far:
        zh.append(f"可区分的长题中，{near} 道支持短答候选，{far} 道偏向另一款。")
        en.append(
            f"Among the distinguishing longer tasks, {near} favored the short-answer "
            f"candidate and {far} favored the alternative."
        )
    if divergent:
        if usage.get("metric") == "total_output":
            zh.append("总输出用量的整体方向与短答候选相反。")
            en.append("Overall output usage points away from the short-answer candidate.")
        else:
            zh.append("推理用量的整体方向与短答候选相反。")
            en.append("Overall reasoning usage points away from the short-answer candidate.")
    zh.append("请在相同设置下独立复测，不能据此确认换模。")
    en.append("Retest independently with the same settings. This cannot establish substitution.")
    message_zh = "".join(zh)
    message_en = " ".join(en)
    info["pair_review"] = {
        "reason": "mixed_tasks" if near and far and not divergent else "opposing_evidence",
        "task_matching": near,
        "task_opposite": far,
        "usage_divergent": divergent,
        "summary_zh": message_zh,
        "summary_en": message_en,
    }
    report.summary_zh = message_zh + " " + report.summary_zh
    report.summary_en = message_en + " " + report.summary_en


def attach_pair_consistency(
    report: VerificationReport,
    query: FingerprintProfile,
    references: tuple[FingerprintProfile, FingerprintProfile],
) -> None:
    """Describe evidence from this run only. Never promote or replace the short-answer ID."""
    info = report.reference_info
    pair = info.get("signed_pair")
    usage = info.get("reasoning_check")
    if (
        report.mode != "identify"
        or info.get("library_version") != 2
        or not pair
        or not usage
        or "pair_consistency" in info
        or len(references) != 2
        or sorted(pair.get("references", [])) != sorted(r.model_id for r in references)
    ):
        return

    shared, exact = tokenizer_agreement(query, *references)
    comparable = shared >= 10 and shared == exact
    tasks = info.get("task_routing") or {}
    native = usage.get("metric") == "total_output"
    expected = 4 if native else 12
    outcome = usage.get("status")
    complete = all(
        type(usage.get(key)) is int and usage[key] == expected
        for key in ("requests", "metered", "matching", "decisive")
    )
    candidate = pair.get("candidate")
    if not comparable:
        status, reason = "limited", "tokenizer"
        zh = "分词证据不足或不一致，不能联合判断。"
        en = "Missing or different token counts prevent a combined assessment."
    elif not candidate or candidate not in pair["references"] or pair.get("reason") != "supported":
        status, reason = "skipped", "no_candidate"
        zh = "没有稳定的短答候选，未追加用量复核。"
        en = "No stable short-answer candidate. Usage check skipped."
    elif outcome == "divergent" or info.get("pair_review"):
        status, reason = "conflict", "usage" if outcome == "divergent" else "tasks"
        zh = "短答与其他证据有分歧，建议独立复测。"
        en = "Other evidence conflicts with short answers. Retest independently."
    elif (
        (usage.get("reason") == "conflict" or outcome == "consistent")
        and usage.get("matching")
        and usage.get("opposite")
    ):
        status, reason = "review", "mixed_usage"
        zh = "追加题目的用量方向不一致，请复测有分歧的题目。"
        en = "Usage votes disagree. Retest the conflicting tasks."
    elif (
        not complete
        or outcome != "consistent"
        or usage.get("reason") is not None
        or type(usage.get("opposite")) is not int
        or usage["opposite"] != 0
        or usage.get("excluded")
    ):
        status, reason = "limited", "incomplete_usage"
        zh = "用量证据不足以完整复核短答候选。"
        en = "Usage evidence is insufficient for full corroboration."
    elif tasks.get("status") in ("review", "clue"):
        status, reason = "review", "task_signal"
        zh = "短答与用量方向一致，其他长题仍有线索待复测。"
        en = "Short answers and usage agree. Other task signals warrant retesting."
    else:
        status, reason = "aligned", "unanimous"
        zh = f"短答与全部 {expected} 道追加题的用量方向一致。"
        en = f"Short answers and all {expected} usage votes agree."

    # A single contrary long task alone is weak. If all complete native
    # counts also miss the candidate range, recommend a targeted retest.
    # A flat series still cannot vote for the other model.
    review = None
    if status == "limited" and reason == "incomplete_usage" and native:
        near, far = _outcome_counts(pair, tasks)
        if (
            outcome == "limited"
            and usage.get("reason") in ("flat_usage", "flat_reference")
            and near == 0
            and far == 1
            and usage.get("provider") in ("anthropic", "gemini")
            and all(ref.provider == usage["provider"] for ref in references)
            and all(
                type(usage.get(k)) is int and usage[k] == expected
                for k in ("requests", "answered", "metered", "decisive", "opposite")
            )
            and type(usage.get("matching")) is int
            and usage["matching"] == 0
            and usage.get("excluded") == {}
        ):
            review = "task_and_flat_usage"
            zh += (
                "一道长题与短答候选有分歧，追加输出计数也全部超出该候选的参考范围。"
                "计数缺少变化，无法确定来源。建议单独复测长题和输出用量。"
            )
            en += (
                " One longer task disagrees with the short-answer candidate. All additional "
                "output counts also fall outside its range. Flat counts cannot identify a source. "
                "Retest the longer task and output usage independently."
            )
    if comparable:
        zh += f"共同的 {shared} 项分词计数一致，只用于检查可比性。"
        en += f" All {shared} shared tokenizer counts match and only establish comparability."
    zh += "结果仅限这两款，不能证明身份。"
    en += " This comparison is limited to this pair and cannot establish identity."
    info["pair_consistency"] = {
        "status": status,
        "reason": reason,
        **({"review": review} if review else {}),
        "tokenizer_shared": shared,
        "tokenizer_exact": exact,
        "summary_zh": zh,
        "summary_en": en,
    }
