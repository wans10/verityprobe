"""Explain settings mismatches without assigning identity or a comparable score."""

from __future__ import annotations

from itertools import combinations

from verityprobe import answer_review, review_panel
from verityprobe.coded import coded, signed_version
from verityprobe.cross_provider import _original_panel
from verityprobe.family_review import _complete, _panel
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.stats import _tokenizer_status, compare_tokenizer_profiles


def _consistent_framing(reference: dict[str, int], sample: dict[str, int]) -> bool:
    """Could one scale and offset, ±1 token and two outliers explain the data?

    At a fixed slope a, any intercept within ±1 of y - a*x works.
    A feasible subset has a least nonnegative slope, either zero or
    where two such intervals touch. Use integers even at the boundaries.
    """
    points = sorted((value, sample[k]) for k, value in reference.items())
    slopes = {(0, 1)}
    for (x, y), (xx, yy) in combinations(points, 2):
        if xx > x and yy - y > 2:
            slopes.add((yy - y - 2, xx - x))
    for num, den in slopes:
        residuals = sorted(y * den - x * num for x, y in points)
        # With at most two exclusions, three contiguous windows suffice.
        if any(residuals[i + 9] - residuals[i] <= 2 * den for i in range(3)):
            return True
    return False


def _different_counts(q: FingerprintProfile, refs: list[FingerprintProfile]) -> bool:
    meter = q.tokenizer
    baseline = meter.baseline_prompt_tokens
    if (
        not meter.available
        or type(baseline) is not int
        or not 0 < baseline <= 10_000_000
        or not review_panel.valid_deltas(meter.deltas)
        or q.protocol_dna.same_prompt_token_oscillations
        or any(len(row.prompt_token_variants) > 1 for row in q.single_token.values())
        or len(refs) != 12
    ):
        return False
    for ref in refs:
        other = ref.tokenizer
        if (
            not review_panel.valid_deltas(other.deltas)
            or _tokenizer_status(compare_tokenizer_profiles(meter, other)) != "fail"
            or _consistent_framing(other.deltas, meter.deltas)
        ):
            return False
    return True


def _status(
    report: VerificationReport,
    q: FingerprintProfile,
    ref: FingerprintProfile,
    refs: list[FingerprintProfile],
) -> tuple[str, str]:
    """Only complete scans with agreement on one local control can be prioritized."""
    stats = report.probe_stats
    drift = stats.get("within_scan") or {}
    layer = next((item for item in report.layers if item.name == "single_token"), None)
    if (
        not _complete(q)
        or stats.get("usable_answers") != 180
        or stats.get("error_count") != 0
        or stats.get("rejected_answers") != 0
        or stats.get("empty_count") != 0
        or stats.get("tokenizer_truncation")
        or drift.get("available") is not True
        or drift.get("suspect") is not False
        or report.reference_info.get("task_routing", {}).get("status") == "review"
        or report.reference_info.get("count_conflict")
        or not layer
        or not layer.available
        or layer.details.get("sufficient_data") is not True
        or layer.details.get("paired_answers") != 180
    ):
        return "quality", "not_checked"
    if not _different_counts(q, refs):
        return "meter", "not_checked"
    p = layer.details.get("permutation_p")
    excess = layer.details.get("excess_jsd")
    if (
        layer.status != "fail"
        or type(p) not in (int, float)
        or not 0 < p <= 0.002
        or type(excess) not in (int, float)
        or not 0.06 <= excess <= 1
    ):
        return "answers", "not_checked"
    # Aligned rows may contain observed words. Reopen the signed, fully coded
    # panel, then apply the frozen 153 two-question omissions on each sibling.
    try:
        release = answer_review.decode_release(
            answer_review.BUNDLED.with_name("library-expanded-v1.json").read_bytes()
        )
    except (answer_review.LibraryError, OSError):
        return "quality", "not_checked"
    if release.version != 3 or len(release.profiles) != 12:
        return "quality", "not_checked"
    outcome = answer_review._review(q, ref.model_id, release.profiles)
    if outcome.status != "retest":
        return "answers", "not_checked"
    rows = answer_review._rows(q)
    tables = [answer_review._rows(r) for r in release.profiles]
    if not rows or not all(tables):
        return "quality", "not_checked"
    support = review_panel.corroborate(rows, tables, deltas=q.tokenizer.deltas)
    return ("priority" if support == "supported" else "unconfirmed"), support


def attach_settings_review(
    report: VerificationReport,
    q: FingerprintProfile,
    ref: FingerprintProfile,
    candidates: list[FingerprintProfile],
    *, allow_repeat: bool = False,
) -> None:
    """A diagnostic for ordinary standard scans. Never relax pinned protocol checks."""
    info = report.reference_info
    options = q.sampling_settings
    if (
        report.mode != "registry"
        or report.verdict != "INCONCLUSIVE"
        or report.similarity_status != "sampling_mismatch"
        or report.probe_stats.get("depth") != "standard"
        or q.model_id != report.claimed_model
        or q.depth != "standard"
        or q.source == "demo"
        or q.provider == "mock"
        or signed_version(q) is not None
        or info.get("model_id") != ref.model_id
        or info.get("sampling_mismatch") is not True
        or info.get("library_version") != 3
        or info.get("matched_settings")
        or info.get("direct_check")
        or "settings_review" in info
        or ref.family not in ("openai", "google")
        or ref.sampling_settings.get("reasoning_effort") != "low"
        or ref.sampling_settings.get("supports_temperature") is not False
        or options.get("reasoning_effort", "missing") not in (None, "none")
        or options.get("api_mode") not in ("chat_completions", "responses", "generateContent")
        or type(options.get("supports_temperature")) is not bool
        or info.get("sampling_settings") != ref.sampling_settings
        or report.probe_stats.get("sampling_settings") != options
    ):
        return
    refs = _panel(candidates, ref)
    observed = (q, *(c for c in candidates if not coded(c)))
    if not _original_panel(refs, observed):
        return
    reason, support = _status(report, q, ref, refs)
    info["settings_review"] = {
        "reason": reason,
        "corroboration": support,
        "protocol": ref.sampling_settings["api_mode"],
        "same_samples": True,
        "changes_verdict": False,
    }
    protocol = "Responses" if ref.family == "openai" else "generateContent"
    if reason == "priority":
        report.summary_zh += (
            " 建议优先复测。短答和 12 项分词增量均支持同一份本地对照。"
            "统计复用本批回答，无法确认换模或实际来源。"
        )
        report.summary_en += (
            " Prioritize a retest. Short answers and all 12 token deltas support the same local control."
            " These checks reuse one sample and cannot establish a substitution or identify its source."
        )
    if allow_repeat:
        return
    report.summary_zh += (
        f" 请确认网关支持 {protocol}，使用标准档“直接替换核验”按基准的 low 推理设置另取样本。"
        "本次没有追加请求，另行复测可能产生费用。"
    )
    report.summary_en += (
        f" Confirm {protocol} support and run a new standard direct check with low reasoning effort."
        " No extra requests were sent. A new scan may incur charges."
    )
