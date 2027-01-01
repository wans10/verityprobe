"""One standard batch, two time windows. A settings mismatch can warrant a retest only."""

from __future__ import annotations

from collections import Counter

from verityprobe import answer_review, repeat_check
from verityprobe.bursts import Rounds
from verityprobe.coded import answer_code, coded, signed_version
from verityprobe.cross_provider import _original_panel
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.repeat_run import Observation
from verityprobe.sibling import STANDARD
from verityprobe.task_coverage import task_coverage
from verityprobe.within_provider import _histogram, _tail


def _five_draws(left, right, other_n):
    """Exact randomization of five draws against five or ten, per prompt."""
    if other_n not in (5, 10) or left.keys() != STANDARD or right.keys() != STANDARD:
        raise ValueError("Expected two complete prompt sets")
    table = {}
    for k in STANDARD:
        a, b = left[k], right[k]
        if (
            sum(a.values()) != 5
            or sum(b.values()) != other_n
            or any(type(n) is not int or n <= 0 for row in (a, b) for n in row.values())
        ):
            raise ValueError("Invalid window counts")
        hist = _histogram(tuple(sorted((Counter(a) + Counter(b)).values())), 5, other_n)
        score = sum(max(0, 2 * n - (10 // other_n) * b.get(w, 0)) for w, n in a.items())
        table[k] = score, hist
    return table


def _consistent(left, right):
    """Reject both unusually close copies and temporal changes. Include ties."""
    table = _five_draws(left, right, 5)
    reverse = {k: (10 - score, hist[::-1]) for k, (score, hist) in table.items()}
    return all(_tail(t, g) >= 0.01 for t in (table, reverse) for g in (STANDARD, CHOICES, OTHER))


def _outside(left, right, refs):
    # Both halves share the same references. Require every check, never multiply p-values.
    if not _consistent(left, right):
        return False
    for p in refs:
        rows = answer_review._rows(p)
        if not rows:
            return False
        baseline = {k: r.counts for k, r in rows.items()}
        for half in (left, right):
            table = _five_draws(half, baseline, 10)
            if _tail(table, STANDARD) > 0.001 or any(
                _tail(table, g) > 0.01 for g in (CHOICES, OTHER)
            ):
                return False
    return True


def _signed_refs(snapshot: list[FingerprintProfile]) -> list[FingerprintProfile]:
    """Accept only the complete, official V3 panel.

    Personal profiles are useful for ordinary comparisons, but they must not
    become a local control for this stronger screen. A cloned or extra coded
    row also invalidates the complete-panel check.
    """
    signed = [
        p for p in snapshot if coded(p) and p.source == "official" and p.provider != "mock"
    ]
    if len(signed) != 12 or any(signed_version(p) != 3 for p in signed):
        return []
    for field in ("model_id", "profile_id"):
        labels = Counter(getattr(p, field).strip().casefold() for p in snapshot)
        if any(labels[getattr(p, field).strip().casefold()] != 1 for p in signed):
            return []
    return signed if _original_panel(signed) else []


def attach(
    report: VerificationReport,
    sample: FingerprintProfile,
    refs: list[FingerprintProfile],
    order: Rounds,
    observation: Observation,
) -> None:
    """Called only after settings_review authenticates the active V3 panel."""
    info = report.reference_info
    settings = info.get("settings_review", {})
    if (
        settings.get("reason") not in ("priority", "unconfirmed")
        or report.mode != "registry"
        or report.verdict != "INCONCLUSIVE"
        or report.similarity_status != "sampling_mismatch"
        or report.confidence != 0
        or not report.identification
        or report.identification.level != "unknown"
        or report.identification.model_id is not None
        or sample.source != "user"
        or sample.provider not in ("openai", "openai_compat", "gemini")
        or info.get("library_version") != 3
        or info.get("sampling_mismatch") is not True
        or info.get("direct_check")
        or info.get("matched_settings")
        or info.get("task_routing", {}).get("status") == "review"
        or info.get("count_conflict")
        or info.get("metering_review")
        or observation.deltas is not None
        or observation.changed
        or observation.repeated
        or observation.missing_id
        or len(observation.ids) != 203
        or observation.settings != sample.sampling_settings
        or sample.sampling_settings.get("supports_temperature") is not False
        or report.probe_stats.get("excluded_outputs")
        or any(len(row.prompt_token_variants) != 1 for row in sample.single_token.values())
        or order.keys() != STANDARD
        or sample.single_token.keys() != STANDARD
        or any(
            len(v) != 10 or not all(v) or Counter(v) != sample.single_token[k].counts
            for k, v in order.items()
        )
    ):
        return
    refs = _signed_refs(refs)
    if not any(
        p.model_id == info.get("model_id") and p.family in ("openai", "google") for p in refs
    ):
        return
    tasks = task_coverage(sample)
    if (tasks["hard_completed"], tasks["behavior_completed"]) != (4, 6):
        return

    # The original (unaligned) signed rows and both five-draw windows use opaque codes.
    def window(start):
        return {
            k: Counter(answer_code(k, v) for v in values[start : start + 5])
            for k, values in order.items()
        }

    if (
        not _outside(window(0), window(5), refs)
        or repeat_check.screen(sample, report.probe_stats, refs, first=True) != "eligible"
    ):
        return

    info["single_pass"] = {
        "action": "retest",
        "original_verdict": report.verdict,
        "same_samples": True,
        "windows": 2,
        "per_window": 90,
        "references": 12,
        "extra_calls": 0,
    }
    report.composite_similarity = None
    report.verdict = "SUSPICIOUS_MODIFIED"
    report.summary_zh = (
        "建议复测。前后各 90 条短答在两组题中都偏离全部 12 份签名参考，分词计数也不符。"
        "这两个时段来自同一次采样。推理设置不同，无法确认换模或判断实际来源。"
        "请先核对网关的协议转换、计量与推理设置，再按原生协议独立复测。"
    )
    report.summary_en = (
        "Retest recommended. Both 90-answer windows differed from all 12 signed references "
        "in both prompt groups, and token counts also differed. The windows share one scan. "
        "Reasoning settings differ, so substitution and identity remain unconfirmed. "
        "Check gateway conversion, metering and settings before a fresh native-protocol retest."
    )
