"""Markdown and JSON report exporters."""

from __future__ import annotations

import json

from verityprobe.config import redact_secret_values
from verityprobe.models import VerificationReport, followup_failure
from verityprobe.probes.single_token import PROBE_BY_ID

VERDICT_LABELS = {
    "VERIFIED_GENUINE": "✅ 未检出明显差异 / No substantial difference detected",
    "SUSPICIOUS_MODIFIED": "⚠️ 存在差异，建议复测 / Check differences",
    "FAKE_SPOOFED": "🚨 明显偏离基准，疑似换模 / Suspected substitution (FAKE SPOOFED)",
    "INCONCLUSIVE": "❓ 证据不足 / INCONCLUSIVE",
}


def similarity_text(report: VerificationReport) -> str:
    """Format one consistent metric for the terminal and exported reports."""
    status = report.similarity_status
    if status == "measured" and report.composite_similarity is not None:
        return f"{report.composite_similarity:.1%}"
    short = next((layer for layer in report.layers if layer.name == "single_token"), None)
    if short:
        fresh = short.details.get("routing", {}).get("followup", {})
        if fresh.get("available") is False:
            return f"不适用（{followup_failure(fresh)[1]}）"
    reasons = {
        "no_reference": "缺少可比基准",
        "preflight_failed": "接口预检失败",
        "sampling_mismatch": "采样或推理设置不可比",
        "unstable_reference": "基准短答分布不稳定" if report.reference_info.get("unstable_answers") else "基准计数不稳定",
        "service_template": "检测到重复服务状态或模板回复",
        "insufficient_data": "有效短答不足",
        "insufficient_tasks": "完整行为题或难题回答不足",
        "insufficient_windows": "至少一个时段的有效短答不足",
        "unavailable": "本次无法判定",
    }
    return f"不适用（{reasons[status]}）"


_REJECTION_LABELS = {
    "request_error": ("请求失败", "Request failed"),
    "truncated": ("输出截断", "Truncated response"),
    "empty": ("空回复", "Empty reply"),
    "reasoning": ("思考标签未闭合或无可见答案", "Unfinished reasoning or no visible answer"),
    "service": ("疑似服务提示或拒答", "Possible service message or refusal"),
    "template": ("跨题重复模板", "Repeated template across prompts"),
    "multiple_words": ("要求单词，收到多个词", "Multiple words in a single-word response"),
    "markup": ("词内格式标记", "Formatting inside a word"),
    "script": ("包含非拉丁字母", "Non-Latin letters"),
    "length": ("长度不符", "Invalid length"),
    "choice": ("不在可选范围内", "Outside the allowed choices"),
    "number": ("整数格式或范围不符", "Invalid integer or range"),
    "format": ("格式不符", "Unsupported format"),
}

def short_rejection_notes(report: VerificationReport, *, english: bool = False) -> list[str]:
    """Render finite codes and counts only, also for imported reports."""
    stats = report.probe_stats
    scopes = (
        (stats, "目标", "Target"),
        (stats.get("target"), "中转站", "Relay"),
        (stats.get("official"), "官方对照", "Official"),
        (stats.get("repeat_usage"), "第二轮", "Second round"),
    )
    notes = []
    for section, zh, en in scopes:
        items = section.get("short_rejections") if isinstance(section, dict) else None
        if not isinstance(items, dict):
            continue
        for probe_id, probe in PROBE_BY_ID.items():
            counts = items.get(probe_id)
            if not isinstance(counts, dict):
                continue
            for code, labels in _REJECTION_LABELS.items():
                n = counts.get(code)
                if type(n) is int and 1 <= n <= 30:
                    name = probe.label_en if english else probe.label_zh
                    notes.append(
                        f"{en if english else zh} · {name} ({probe_id}) · {labels[int(english)]} × {n}"
                    )
    return notes


def repeat_note(report: VerificationReport, *, english: bool = False) -> str:
    item = report.reference_info.get("repeat_check")
    if report.mode != "registry" or not isinstance(item, dict):
        return ""
    n, reason = item.get("extra_calls"), item.get("reason")
    if type(n) is not int or not 0 <= n <= 193 or item.get("limit") != 193:
        return ""
    if reason == "replicated":
        if (item.get("triggered") is not True or n != 193 or report.verdict != "FAKE_SPOOFED"
                or item.get("original_verdict") != "INCONCLUSIVE"
                or report.similarity_status != "sampling_mismatch"):
            return ""
        return ("The shift recurred in two samples. No source is assigned." if english
                else "两轮均观察到相同方向的偏移，未指定替代来源。")
    if item.get("triggered") is not False or item.get("original_verdict") != report.verdict:
        return ""
    if reason == "partial_retest":
        key, turn = item.get("omitted_probe"), item.get("missing_round")
        if (
            n != 193 or item.get("review_one_missing") is not True
            or report.verdict != "INCONCLUSIVE" or report.confidence != 0
            or report.similarity_status != "sampling_mismatch"
            or report.composite_similarity is not None or report.reference_info.get("library_version") != 3
            or type(turn) is not int or turn not in (1, 2)
            or key not in ("animal_en", "fruit_en", "color_en")
            or item.get("retained_prompts") != 17 or item.get("paired_answers") != 170
        ):
            return ""
        stats = report.probe_stats
        repeat = stats.get("repeat_usage")
        if not isinstance(repeat, dict) or repeat.get("total_calls") != n:
            return ""
        affected, other = (stats, repeat) if turn == 1 else (repeat, stats)
        if affected.get("short_rejections") != {key: {"multiple_words": 1}} or other.get("short_rejections"):
            return ""
        if type(affected["short_rejections"][key]["multiple_words"]) is not int:
            return ""
        if english:
            return (
                f"Round {turn} had one multi-word reply. Excluded {key} from both rounds."
                " A shift persisted across 17 prompts (170 answers per round). Inconclusive."
                " Consider a separate retest with aligned settings. 193 additional requests."
            )
        return (
            f"第 {turn} 轮有一条多词回复，双方均排除 {key} 整题。"
            "保留 17 题，每轮 170 条短答，仍观察到偏移。证据不足，建议对齐设置另行复测。追加请求 193 次。"
        )
    labels = {
        "not_needed": ("首轮未满足追加条件。", "The first scan did not qualify."),
        "quality": ("回答或稳定性检查不完整。", "Incomplete responses or stability checks."),
        "meter": ("两轮计数不同或计量证据不足。", "Different counts or insufficient metering evidence."),
        "variation": ("短答变化不足。", "Insufficient short-answer variation."),
        "reference": ("部分签名参考仍无法排除。", "Some signed references remain plausible."),
        "settings": ("请求设置发生变化。", "Request settings changed."),
        "replay": ("样本过于相似或回执重复，请排查缓存。", "Near-copy or repeated response ID. Check caching."),
        "shift": ("两轮回答分布不稳定。", "The answer distributions were unstable."),
        "margin": ("两轮之间的相似性优势不足。", "Insufficient evidence of closer agreement between rounds."),
    }
    if not isinstance(reason, str) or reason not in labels:
        return ""
    # Older reports only recorded the broad reason. Never infer a specific failed test.
    detail = item.get("detail")
    message = labels[reason]
    if isinstance(detail, str) and report.verdict == "INCONCLUSIVE":
        if reason == "margin" and n == 193:
            message = {
                "round_distance": ("两轮短答分布的距离超出允许范围。", "The distance between rounds was outside the accepted range."),
                "reference_data": ("签名参考数据不完整。", "Incomplete signed reference data."),
                "reference_gap": ("两轮短答彼此接近的程度未达到相对签名参考的要求。", "The distance advantage over a signed reference was too small."),
                "choices_omission": ("数字与选择题去掉两题后，相似性优势不足。", "Insufficient agreement after removing two number or choice prompts."),
                "other_omission": ("其他短答去掉两题后，相似性优势不足。", "Insufficient agreement after removing two other short prompts."),
            }.get(detail, message)
        elif reason == "quality" and n == 0 and detail == "first_missing_id":
            message = ("首轮缺少有效回执 ID，未启动第二轮。", "Missing or invalid first-round response ID. No second round.")
        elif reason == "quality" and n > 0:
            message = {
                "truncated": ("第二轮输出被截断，已停止。", "A truncated response stopped the second round."),
                "request_error": ("第二轮请求出错，已停止。", "A failed request stopped the second round."),
                "empty": ("第二轮收到空回复，已停止。", "An empty reply stopped the second round."),
                "invalid_answer": ("第二轮短答无效，已停止。", "An invalid short answer stopped the second round."),
                "missing_id": ("第二轮缺少有效回执 ID，已停止。", "A missing or invalid response ID stopped the second round."),
            }.get(detail, message)
        elif reason == "not_needed" and n == 0 and detail == "first_incomplete":
            message = ("首轮有效短答不足 180 条。", "Fewer than 180 valid short answers in the first round.")
    note = message[int(english)]
    if (
        reason == "margin"
        and detail in ("choices_omission", "other_omission")
        and item.get("review") == "aligned_retest"
        and report.verdict == "INCONCLUSIVE"
        and report.similarity_status == "sampling_mismatch"
        and report.composite_similarity is None
        and n == 193
    ):
        note += (
            " The full set still shows a shift after any two omissions. Evidence remains inconclusive."
            " Consider a separate scan with aligned settings. It may incur charges."
            if english else
            "全卷去掉任意两题后仍有偏移，证据仍不足。建议对齐推理设置后另行复测，可能产生费用。"
        )
        prior = report.reference_info.get("settings_review")
        if (
            isinstance(prior, dict)
            and prior.get("reason") == "priority"
            and prior.get("corroboration") == "supported"
            and report.reference_info.get("library_version") == 3
            and report.confidence == 0
        ):
            if item.get("control_check") == "supported":
                note += (
                    " Both rounds also agreed with the same independent local control."
                    " This cannot identify the model."
                    if english else
                    "两轮短答和分词增量都与同一份独立本地对照相符，无法确认实际型号。"
                )
            elif item.get("control_check") == "unconfirmed":
                note += (
                    " The independent local control did not corroborate both rounds."
                    if english else "独立本地对照未能同时印证两轮结果。"
                )
    return note + (f" Extra requests: {n}." if english else f" 追加请求 {n} 次。")


def settings_note(report: VerificationReport, *, english: bool = False) -> str:
    """Show the required protocol and the constraint on a cross-settings comparison."""
    info = report.reference_info
    item = info.get("settings_review")
    repeat = info.get("repeat_check")
    if isinstance(repeat, dict) and repeat.get("extra_calls"):
        return ""
    if (
        report.mode != "registry"
        or report.verdict != "INCONCLUSIVE"
        or report.similarity_status != "sampling_mismatch"
        or info.get("library_version") != 3
        or info.get("sampling_mismatch") is not True
        or info.get("matched_settings") or info.get("direct_check")
        or not isinstance(item, dict)
        or item.get("changes_verdict") is not False
        or item.get("same_samples") is not True
        or item.get("protocol") not in ("responses", "generateContent")
    ):
        return ""
    reason, status = item.get("reason"), item.get("corroboration")
    if reason == "priority" and status == "supported":
        messages = ("优先复测，仍须对齐参数。", "Prioritize a retest with aligned settings.")
    elif reason == "unconfirmed" and status in ("disabled", "unmetered", "unavailable", "no_support"):
        messages = {
            "disabled": ("未配置本地对照。", "Local controls are disabled."),
            "unmetered": ("本地对照缺少分词增量。", "Local controls lack token deltas."),
            "unavailable": ("本地对照不可用或校验失败。", "Local controls were unavailable or invalid."),
            "no_support": ("本地对照未同时印证短答和计数。", "No local control corroborated both signals."),
        }[status]
        messages = (
            "短答偏离声明厂商的四份参考，分词增量与 12 份签名参考均有差异。"
            + messages[0] + "设置或网关计量也可能影响结果，来源未确认。",
            "Replies differ from all four references for the declared provider. Token deltas differ from all 12 signed references. "
            + messages[1] + " Settings or gateway metering may contribute. The source is unconfirmed.",
        )
    elif status == "not_checked" and reason in ("quality", "meter", "answers"):
        messages = {
            "quality": ("样本完整性或稳定性不足。", "Sample quality or stability was insufficient."),
            "meter": ("分词证据不足或可由计量方式解释。", "Metering evidence was weak or consistent with a billing adjustment."),
            "answers": ("短答差异不足以排除设置影响。", "Answer differences may reflect the settings."),
        }[reason]
    else:
        return ""
    protocol = "Responses" if item["protocol"] == "responses" else "generateContent"
    return messages[int(english)] + (
        f" For a new scan use {protocol} with --direct-check. No automatic retry."
        if english else f" 复测协议为 {protocol}，命令行可使用 --direct-check。本次未自动重试。"
    )


def control_note(report: VerificationReport, *, english: bool = False) -> str:
    """Only fixed, non-identifying text for a well-formed retest in a direct scan."""
    info = report.reference_info
    review = info.get("answer_review")
    if (
        report.mode != "registry"
        or not isinstance(review, dict)
        or review.get("status") != "retest"
        or review.get("reason") != "outside_reference_group"
        or review.get("same_samples") is not True
        or review.get("changes_verdict") is not False
        or review.get("uses_billing_counts") is not False
        or info.get("library_version") != 3
        or not info.get("direct_check")
        or info.get("matched_settings") is not True
        or info.get("sampling_mismatch") is not False
    ):
        return ""
    labels = {
        "supported": (
            "本批短答更接近一份独立采集的本地参考。建议另取样本复测，不能据此确认实际型号或平台行为。",
            "The same replies are closer to a separately collected local reference. Repeat with a fresh sample. This cannot identify the model or establish what a service did.",
        ),
        "no_support": (
            "本地参考未能印证这条线索。请核对采样设置，仍无法排除库外型号。",
            "Local controls did not corroborate this lead. Check sampling settings. An unrepresented model remains possible.",
        ),
        "unavailable": (
            "本地参考无法读取或未通过校验，仅保留短答复查结果。",
            "Local controls were unavailable or invalid. Only the answer review is available.",
        ),
        "disabled": (
            "未配置本地交叉检查。复测建议仅来自与声明厂商的短答对比。",
            "Local controls are disabled. The retest lead uses only the declared provider’s references.",
        ),
    }
    status = review.get("corroboration")
    return labels[status][int(english)] if isinstance(status, str) and status in labels else ""


def task_evidence(report: VerificationReport, *, english: bool = False) -> str:
    info = report.reference_info.get("task_routing")
    if not isinstance(info, dict):
        return ""
    labels = {
        "review": ("建议复测", "Review"),
        "clue": ("弱线索", "Weak clue"),
        "limited": ("无法确认来源", "Origin unconfirmed"),
    }
    status = info.get("status")
    text = info.get("summary_en" if english else "summary_zh")
    if not isinstance(status, str) or status not in labels or not isinstance(text, str):
        return ""
    refs = [info.get(k) for k in ("reference", "alternative") if info.get(k)]
    context = " / ".join(str(v) for v in refs)
    label = labels[status][int(english)]
    return f"{label} · {context} · {text}"


def sibling_evidence(report: VerificationReport) -> str:
    check = report.reference_info.get("sibling_check")
    if report.mode != "registry" or not isinstance(check, dict):
        return ""
    claim, other = check.get("claim"), check.get("other")
    if not claim or not other:
        return ""
    notes = {
        "claim": f"短答更接近声明型号 {claim}。渠道设置也可能造成差异，已有告警仍需复核。",
        "other": f"短答更接近同族的 {other}，建议核对两款的版本和采样配置后复测。",
        "both": "两个方向都有偏移，无法据此区分渠道变化与混合路由。",
        "unclear": "没有稳定的单一方向，暂时无法区分两款型号。",
        "settings": "请求协议、采样或推理设置不可比，暂不判断偏移方向。",
        "tokenizer": "共同分词计数不足或不一致，暂不判断偏移方向。",
        "unstable": "本轮数据不足或不稳定，暂不判断偏移方向。",
        "low_information": "有区分力的题目不足，暂不判断偏移方向。",
        "repeated": "样本重复或近似重复，无法确认相互独立。",
        "incomplete": "需要完整的标准档短答，每道题各 10 次有效回答。",
    }
    reason = check.get("reason")
    if reason not in notes:
        return ""
    text = f"{claim} 与 {other}。{notes[reason]}"
    if check.get("available"):
        text += (
            f" 短答距离（JSD 越小越接近）分别为 {check['claim_jsd']:.4f} 和 {check['other_jsd']:.4f}。"
            f"朝声明型号的单侧 p = {check['toward_claim_p']:.4g}，"
            f"朝另一型号的单侧 p = {check['toward_other_p']:.4g}，"
            f"各方向阈值 {check['threshold']:.4g}。"
            "仅比较这两份统计，不能确认身份或排除少量分流。"
        )
    retest = report.reference_info.get("sibling_retest")
    if (
        isinstance(retest, dict) and reason == "other" and check.get("available")
        and report.verdict in ("FAKE_SPOOFED", "SUSPICIOUS_MODIFIED")
        and retest.get("alternative") == other and retest.get("same_samples") is True
        and retest.get("stable_prompts") == 18
        and type(p := retest.get("alternative_p")) in (float, int) and 0.05 <= p <= 1
    ):
        text += f" 同批样本与另一款基准的短答检验 p = {p:.4g}，18 次逐题移除均支持该方向。"
    return text


def substitution_evidence(report: VerificationReport, *, english: bool = False) -> str:
    """Describe a strong, internally consistent fixed-claim result without assigning an ID."""
    ref = report.reference_info
    if "fixed_contrast" in ref:
        point = ref["fixed_contrast"]
        if (
            report.mode != "registry"
            or report.verdict != "FAKE_SPOOFED"
            or report.similarity_status != "measured"
            or ref.get("library_version") != 3
            or ref.get("sampling_mismatch") is not False
            or not isinstance(point, dict)
            or point.get("same_samples") is not True
            or point.get("rivals") != 3
            or point.get("original_verdict") != "SUSPICIOUS_MODIFIED"
            or type(point.get("varying_prompts")) is not int
            or not 8 <= point["varying_prompts"] <= 18
        ):
            return ""
        values = [
            point.get(k)
            for k in (
                "overall_p",
                "peer_p",
                "peer_lower_p",
                "toward_p",
                "reverse_p",
                "varying_p",
                "max_direction_p",
                "min_distance_gap",
            )
        ]
        if any(type(v) not in (int, float) or not 0 < v <= 1 for v in values):
            return ""
        full, high, low, toward, reverse, varied, worst, margin = values
        if (
            full > 0.005
            or min(high, low) < 0.01
            or toward > 0.001 / 3
            or reverse < 0.05
            or max(varied, worst) > 0.05 / 3
            or margin <= 1e-12
        ):
            return ""
        if english:
            return (
                f"Across three alternatives the adjusted directional p-value was {3 * toward:.3g}. "
                f"After each of 18 omissions the largest adjusted p-value was {3 * worst:.3g}. "
                "Repeated checks share one sample and cannot establish the actual model."
            )
        return (
            f"按三份其他参考校正后，方向检验 p 值为 {3 * toward:.3g}。"
            f"18 次逐题移除后，最大的校正 p 值为 {3 * worst:.3g}。"
            "复用同一批回答，不能据此确定实际型号。"
        )
    data = ref.get("direct_substitution")
    if (
        report.mode != "registry" or report.verdict != "FAKE_SPOOFED"
        or report.similarity_status != "measured" or ref.get("library_version") != 3
        or ref.get("sampling_mismatch") is not False or not isinstance(data, dict)
        or data.get("triggered") is not True or data.get("same_samples") is not True
        or data.get("original_verdict") != "SUSPICIOUS_MODIFIED"
    ):
        return ""
    tests = [data.get(k) for k in (
        "overall_p", "choice_p", "other_p", "varying_p", "worst_deletion_p"
    )]
    if "full_omissions" in data:
        detail=data["full_omissions"]
        if not isinstance(detail,dict):
            return ""
        worst, margin = detail.get("max_omission_p"), detail.get("min_omission_gap")
        if (
            any(type(x) not in (int,float) or not 0 < x <= 1 for x in [*tests, worst, margin])
            or tests[0] > 0.001 or max(tests[1:4]) > 0.01 or worst > 0.01 or margin <= 1e-12
            or data.get("tokenizer_items") != 12 or data.get("hard_counts") != 4
            or type(data.get("varying_prompts")) is not int or not 8 <= data["varying_prompts"] <= 18
            or not isinstance(data.get("retest_reference"),str) or not data["retest_reference"].strip()
        ):
            return ""
        if english:
            return (
                f"Across 18 leave-one-out tests on 17 prompts, the largest p-value was {worst:.3g}. "
                f"The minimum JS distance advantage over the claim was {margin:.3g}. "
                "The same answers are reused. This does not establish the routed model."
            )
        return (
            f"逐题移除后，剩余 17 题的 18 次检验中最大 p 值为 {worst:.3g}。"
            f"同一份其他参考相对声明的平均 JS 散度优势最小为 {margin:.3g}。"
            "各次检验使用同批回答，无法据此确认实际型号。"
        )
    gap, lead = data.get("claim_gap_bound"), data.get("runner_gap_bound")
    if (
        any(type(x) not in (int, float) or not 0 < x <= 1 for x in [*tests, gap, lead])
        or max(tests[:4]) > 0.001 or tests[4] > 0.01 or gap < 0.06 or lead <= 1e-12
        or data.get("tokenizer_items") not in (11, 12) or data.get("hard_counts") != 4
    ):
        return ""
    if english:
        return (
            f"Largest group p after any single omission: {tests[4]:.3g}. "
            f"After any two omissions the mean JS distance to the claim exceeds the "
            f"distance to the same alternative by at least {gap:.3g}. "
            "These statistics reuse the same 180 short answers."
        )
    return (
        f"逐题删除后，两个题组中最大的 p 值为 {tests[4]:.3g}。"
        f"任意删除两题后，声明参考与样本的平均 JS 散度仍比同一份其他参考至少高 {gap:.3g}。"
        "各项复核共用 180 条短答。"
    )


def directional_evidence(report: VerificationReport, *, english: bool = False) -> str:
    info = report.reference_info.get("directional_shift")
    if (
        report.mode != "registry" or report.verdict != "FAKE_SPOOFED"
        or report.similarity_status != "measured" or not isinstance(info, dict)
        or info.get("original_verdict") != "SUSPICIOUS_MODIFIED"
        or info.get("same_samples") is not True
    ):
        return ""
    k, n = info.get("rivals"), info.get("varying_prompts")
    if type(k) is not int or not 1 <= k <= 3 or type(n) is not int or not 3 <= n <= 18:
        return ""
    ps = [info.get(key) for key in (
        "toward_p", "choice_p", "other_p", "varying_p", "reverse_p", "alternative_p"
    )]
    if any(type(p) not in (int, float) or not 0 < p <= 1 for p in ps):
        return ""
    main, choices, other, varying, reverse, alternative = ps
    if main > 0.001 / k or max(choices, other, varying) > 0.05 / k or min(reverse, alternative) < 0.05:
        return ""
    if english:
        return (
            f"One of {k} other references passed. Directional p = {main:.4g}. "
            f"Numbers and choices {choices:.4g}, other prompts {other:.4g}. "
            f"Keeping only the {n} prompts with varied replies gave p = {varying:.4g}. "
            "These checks reuse the same sample and cannot establish identity."
        )
    return (
        f"另外 {k} 份同厂商参考中仅一份符合条件。整体方向检验 p = {main:.4g}，"
        f"数字与选择题 {choices:.4g}，其余题目 {other:.4g}。"
        f"只保留回答有变化的 {n} 道题后 p = {varying:.4g}。复用同一批样本，不能确认身份。"
    )


def prompt_shift_evidence(report: VerificationReport, *, english: bool = False) -> str:
    """Summarize only complete, consistent measurements from registry verification."""
    info = report.reference_info.get("prompt_shift")
    if (
        report.mode != "registry" or not isinstance(info, dict)
        or info.get("same_samples") is not True or info.get("original_verdict") != "SUSPICIOUS_MODIFIED"
        or report.similarity_status != "measured"
    ):
        return ""
    values = [info.get(k) for k in ("choice_bound", "other_bound", "six_bound", "varying_bound")]
    if any(type(x) not in (int, float) or not 0 < x <= 1 for x in values):
        return ""
    left, right, total, varying = values
    triggered = left <= 0.01 and right <= 0.01 and total <= 0.05 and varying <= 0.05
    if info.get("triggered") is not triggered or report.verdict != (
        "FAKE_SPOOFED" if triggered else "SUSPICIOUS_MODIFIED"
    ):
        return ""
    if english:
        result = "Both groups and the overall check passed the alert thresholds." if triggered else "Retest still advised."
        return (
            f"{result} Adjusted p-value bounds for numbers and choices {left:.4g}, "
            f"other prompts {right:.4g}, six or more shifts overall {total:.4g}, "
            f"and the check excluding unanimous answers {varying:.4g}. "
            "These checks reuse the same answers."
        )
    result = "两组和整体均达到告警条件" if triggered else "保留复测建议"
    return (
        f"{result}。校正后 p 值上界分别为数字与选择题 {left:.4g}、其余题目 {right:.4g}、"
        f"全卷至少六题偏移 {total:.4g}、忽略全相同回答后 {varying:.4g}。复算使用同一批回答。"
    )


def short_answer_evidence(report: VerificationReport) -> str:
    """Report coverage even if no usable pair remains for a permutation test."""
    layer = next((layer for layer in report.layers if layer.name == "single_token"), None)
    if not layer or "coverage" not in layer.details:
        return ""
    data = layer.details
    message = (
        f"共同题数 {data['num_probes']}，有效回答对数 {data['paired_answers']}，"
        f"有效覆盖率 {data['coverage']:.1%}"
    )
    if data.get("target_valid_rate") is not None and data.get("ref_valid_rate") is not None:
        message += (
            f"（目标有效率 {data['target_valid_rate']:.1%}，基准有效率 {data['ref_valid_rate']:.1%}，"
            f"配对覆盖率 {data.get('paired_coverage', data['coverage']):.1%}）"
        )
    if data.get("permutation_p") is not None:
        message += (
            f"，平均 JSD {data['mean_jsd']:.4f}，置换均值 {data['null_mean']:.4f}，"
            f"p = {data['permutation_p']:.4g}（{data['n_permutations']} 次置换，种子 {data['seed']}）"
        )
    return message + "。"


def model_ranking_note(report: VerificationReport) -> str:
    if report.reference_info.get("signed_pair"):
        return "限定两款的候选仅在该范围内成立。常规溯源单独判定，排名第一不代表身份已确认。"
    if report.identification and report.identification.model_id is None:
        return "本次未给出具体型号。下表仅按库内相似度排序，真实版本可能未入库。"
    return ""


def behavior_table(report: VerificationReport) -> list[tuple[str, str, str]]:
    layer = next((item for item in report.layers if item.name == "stylometry"), None)
    if not layer:
        return []
    labels = {
        "pass": "符合", "fail": "不符合", "unknown": "无法判断",
        "truncated": "已截断", "error": "请求失败", "empty": "空回复", "service": "服务提示",
    }
    return [
        (row["label_zh"], labels.get(row["target"], "未记录"), labels.get(row["reference"], "未记录"))
        for row in layer.details.get("checks", [])
    ]


def report_to_markdown(report: VerificationReport) -> str:
    """Render a clean, shareable forensic Markdown report."""
    verdict = VERDICT_LABELS[report.verdict]
    if report.mode == "identify":
        verdict = "家族与版本候选分析 / Attribution only"
    similarity_line = f"- **综合相似度 (Similarity)** {similarity_text(report)}"
    if report.similarity_status == "measured":
        similarity_line += "（仅用于比较，未校准为身份概率）"
    lines: list[str] = [
        f"# VerityProbe 鉴定报告 (`{report.report_id}`)",
        "",
        f"- **结论 (Verdict)** {verdict}",
        similarity_line,
        f"- **宣称模型 (Claimed Model)**: `{report.claimed_model}`",
        f"- **检测目标 (Target URL)**: `{report.target_base_url}`",
        f"- **检测模式 (Mode)**: `{report.mode}`",
        f"- **生成时间 (Time)**: `{report.created_at}`",
        "",
        "## 总结",
        "",
        f"> {report.summary_zh}",
        "",
        f"> {report.summary_en}",
        "",
    ]

    if pair := report.reference_info.get("signed_pair"):
        candidate = pair.get("candidate") or "证据不足 / Inconclusive"
        lines.extend([f"限定两款的短答候选 / Conditional pair candidate (short answers) `{candidate}`", ""])
    if ref_id := report.reference_info.get("model_id"):
        lines.extend([f"对照模型 `{ref_id}`", ""])
    if version := report.reference_info.get("library_version"):
        lines.extend([f"签名参考库 / Signed library v{version}", ""])
    if report.identification and report.mode != "identify":
        lines.extend([f"> {report.identification.summary_zh}", f"> {report.identification.summary_en}", ""])

    if report.reference_info.get("matched_settings") and not report.reference_info.get("direct_check"):
        lines.extend(["已按签名基准设置请求参数 / Applied signed request settings", ""])
    if coverage := report.reference_info.get("pair_coverage"):
        lines.extend(["## 短答分流盲区 / Short-answer routing limits", "",
                      coverage["summary_zh"], "", coverage["summary_en"], ""])
    if joint := report.reference_info.get("pair_consistency"):
        lines.extend(["## 联合复核 / Combined check", "", joint["summary_zh"], "",
                      joint["summary_en"], ""])
    if usage := report.reference_info.get("reasoning_check"):
        heading = ("## 输出用量复核 / Total output usage" if usage.get("metric") == "total_output"
                   else "## 推理用量复核 / Reasoning usage")
        lines.extend([heading, "", usage["summary_zh"], "",
                      usage["summary_en"], ""])
    if rejected := short_rejection_notes(report):
        lines.extend(["## 未计入的短答 / Excluded short answers", ""])
        for zh, en in zip(rejected, short_rejection_notes(report, english=True), strict=True):
            lines.append(f"- {zh} / {en}")
        lines.append("")
    if note := repeat_note(report):
        lines.extend(["## 双轮复核 / Repeat check", "", note, "", repeat_note(report, english=True), ""])
    if note := settings_note(report):
        lines.extend(["## 推理设置复核 / Reasoning settings", "", note, "", settings_note(report, english=True), ""])
    if note := control_note(report):
        lines.extend(["## 本地交叉检查 / Local controls", "", note, "", control_note(report, english=True), ""])
    if task := task_evidence(report):
        lines.extend(["## 长题分流复核 / Task routing", "", task, "", task_evidence(report, english=True), "",
                      "短答候选不代表长题来源。 / Short answers cannot establish who served longer tasks.", ""])
    if direct := substitution_evidence(report):
        lines.extend(["## 直接替换复核 / Direct substitution", "", direct, "",
                      substitution_evidence(report, english=True), ""])
    if direction := directional_evidence(report):
        lines.extend(["## 同厂商偏移方向 / Same-provider shift", "", direction, "",
                      directional_evidence(report, english=True), ""])
    if shift := prompt_shift_evidence(report):
        lines.extend(["## 分组短答复核 / Prompt groups", "", shift, "",
                      prompt_shift_evidence(report, english=True), ""])
    if sibling := sibling_evidence(report):
        lines.extend(["## 同族型号复核", "", sibling, ""])

    if evidence := short_answer_evidence(report):
        lines.extend(["## 短答分布检验", "", evidence, ""])
        if report.per_probe_jsd:
            lines.extend([
                "p 值描述两端同分布时出现至少同等差异的可能性。身份和其他请求的路由仍需独立核验。",
                "",
            ])

    if report.red_flags:
        lines.append("## 异常告警 (Red Flags)")
        lines.append("")
        for flag in report.red_flags:
            lines.append(f"- {flag}")
        lines.append("")

    if report.layers:
        lines.append("## 五层取证结果")
        lines.append("")
        lines.append("| 检测层 | 状态 | 相似度 | 权重 | 说明 |")
        lines.append("|---|---|---|---|---|")
        layer_names = {
            "single_token": "短答分布 (JSD)",
            "tokenizer": "差分 Tokenizer 指纹",
            "hard_probes": "高难度防分流探针",
            "api_tail": "低频回答检查",
            "stylometry": "行为风格与排版特征",
        }
        for layer in report.layers:
            score = f"{layer.score:.1%}" if layer.available else "—"
            status_map = {"pass": "通过", "warn": "警告", "fail": "不匹配", "skipped": "跳过"}
            lines.append(
                f"| {layer_names.get(layer.name, layer.name)} | "
                f"{status_map.get(layer.status, layer.status)} | "
                f"{score} | {layer.weight * 100:.0f}% | {layer.summary_zh} |"
            )
        lines.append("")

    if checks := behavior_table(report):
        lines.extend([
            "## 行为题逐项对照", "",
            "只检查列出的回答特征。逐项结果不参与评分或模型识别。", "",
            "| 检查项 | 目标 | 基准 |", "|---|---|---|",
        ])
        lines.extend(f"| {label} | {target} | {ref} |" for label, target, ref in checks)
        lines.append("")

    if report.hard_probe_comparison:
        lines.append("## 高难度防分流探针逐题对比")
        lines.append("")
        lines.append("| 题目 | 中转站得分 | 基准得分 | 差值 | 未通过项 |")
        lines.append("|---|---|---|---|---|")
        for row in report.hard_probe_comparison:
            fails = ", ".join(row.get("target_checks_failed") or []) or "—"
            diff = row.get("diff", 0.0)
            lines.append(
                f"| {row['label_zh']} | {row['target_score'] * 100:.0f}% | "
                f"{row['ref_score'] * 100:.0f}% | {diff * 100:+.0f}% | {fails} |"
            )
        lines.append("")

    if report.api_tail and report.api_tail.get("available"):
        at = report.api_tail
        lines.append("## 低频回答检查（探索性）")
        lines.append("")
        lines.append(
            f"- 对齐温度 `T̂`: **{at.get('aligned_temperature', 1.0)}** | "
            f"异常尾部计数 `K / N`: **{at.get('tail_count', 0)} / {at.get('total_responses', 0)}** "
            f"(99% 阈值 `τ = {at.get('tail_threshold_99', 0)}`) | "
            "该统计量与短答检验共用样本，不能推算实际换模比例。"
        )
        lines.append("")

    if report.closest_families:
        lines.append("## 库内家族相似度排名")
        lines.append("")
        lines.append("| 排名 | 家族 | 最高相似度 |")
        lines.append("|---|---|---|")
        for idx, fam in enumerate(report.closest_families, start=1):
            lines.append(
                f"| #{idx} | {fam['label_zh']} | {fam['best_similarity'] * 100:.1f}% |"
            )
        lines.append("")

    if report.closest_models:
        lines.append("## 库内模型相似度排名（仅供比较）")
        lines.append("")
        if note := model_ranking_note(report):
            lines.extend([note, ""])
        lines.append("| 排名 | 模型 ID | 家族 | 共同题数 | 综合相似度 | JSD |")
        lines.append("|---|---|---|---|---|---|")
        for idx, m in enumerate(report.closest_models, start=1):
            lines.append(
                f"| #{idx} | `{m.model_id}` | {m.family} | {m.shared_probes} | "
                f"{m.composite_similarity * 100:.1f}% | {m.jsd_distance:.3f} |"
            )
        lines.append("")

    if report.probe_stats:
        lines.append("## 探针统计")
        lines.append("")
        lines.append(
            f"- 探针调用数（不含额外重试） {report.probe_stats.get('total_calls', '-')} | "
            f"错误数: {report.probe_stats.get('error_count', 0)} | "
            f"空回复数: {report.probe_stats.get('empty_count', 0)} | "
            f"耗时: {report.probe_stats.get('duration_s', '-')}s | "
            f"Token: {report.probe_stats.get('prompt_tokens', 0)} in / {report.probe_stats.get('completion_tokens', 0)} out"
        )
        diag = report.probe_stats.get("diagnostics")
        if isinstance(diag, dict):
            lines.append("")
            lines.append("### 接口连通性与协议诊断")
            lines.append("")
            for side_key, side_label in (("target", "中转站"), ("official", "官方对照")):
                info = diag.get(side_key)
                if not isinstance(info, dict):
                    continue
                status = "预检通过" if info.get("ok") else "预检失败"
                if info.get("rejected_answers") and not info.get("usable_answers"):
                    status += "，无有效短答"
                mode = info.get("api_mode") or "-"
                effort = info.get("reasoning_effort") or "default/none"
                tok_p = info.get("token_param") or "-"
                err = info.get("error") or ""
                extra = f" | 错误: `{err}`" if err else ""
                lines.append(
                    f"- **{side_label}**: {status} | 接口: `{mode}` | 令牌参数: `{tok_p}` | 思考强度: `{effort}`{extra}"
                )
        lines.append("")

    lines.append("---")
    lines.append("_Generated by [VerityProbe](https://github.com/wans10/verityprobe). Review the URL and diagnostics before sharing._")
    return redact_secret_values("\n".join(lines))


def report_to_json(report: VerificationReport) -> str:
    return redact_secret_values(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
