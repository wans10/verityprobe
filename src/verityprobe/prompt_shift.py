"""Check whether strong answer shifts extend across distinct standard prompt groups."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import comb

from verityprobe.coded import align, coded, signed_version
from verityprobe.family_review import _complete
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.probes.single_token import PROBE_BY_ID, normalize_single_token_answer
from verityprobe.registry import _compute_profile_sha256
from verityprobe.sibling import STANDARD, tokenizer_agreement
from verityprobe.stats import compare_single_token_profiles

# Freeze the partition by probe category, independently of the observed answers.
CHOICES = frozenset(k for k in STANDARD if PROBE_BY_ID[k].category in {"number", "choice"})
OTHER = STANDARD - CHOICES
N = 10
TOTAL = comb(2 * N, N)


@lru_cache(maxsize=1024)
def _tail(frequencies: tuple[int, ...], gap: int) -> float:
    """Exact upper tail of the maximum absolute count gap, conditional on pooled counts.

    Count assignments where *every* gap is strictly smaller than the observed
    maximum. The complement includes ties and accounts for selecting a symbol.
    """
    if gap == 0:
        return 1.0
    ways = [1] + [0] * N
    for count in frequencies:
        nxt = [0] * (N + 1)
        for take in range(min(count, N) + 1):
            if abs(2 * take - count) >= gap:
                continue
            weight = comb(count, take)
            for used in range(N - take + 1):
                nxt[used + take] += ways[used] * weight
        ways = nxt
    return (TOTAL - ways[N]) / TOTAL


def _prompt_p(left: dict[str, int], right: dict[str, int]) -> float:
    pooled = Counter(left) + Counter(right)
    gap = max(abs(left.get(w, 0) - right.get(w, 0)) for w in pooled)
    return _tail(tuple(sorted(pooled.values())), gap)


def _bound(values: list[float], required: int) -> float:
    """Bonferroni partial conjunction bound. No independence across prompts required."""
    return min(1.0, (len(values) - required + 1) * sorted(values)[required - 1])


def _usable(p: FingerprintProfile) -> bool:
    if (
        p.source == "demo"
        or p.provider == "mock"
        or not _complete(p)
        or type(p.tokenizer.baseline_prompt_tokens) is not int
        or p.tokenizer.baseline_prompt_tokens <= 0
        or sum(len(row.counts) > 1 for row in p.single_token.values()) < 3
    ):
        return False
    if coded(p):
        return p.source == "official" and signed_version(p) in (2, 3)
    return all(
        normalize_single_token_answer(k, w) == w
        for k, row in p.single_token.items()
        for w in row.counts
    )


def _comparable(query: FingerprintProfile, ref: FingerprintProfile) -> bool:
    if (
        len(CHOICES) != 9
        or len(OTHER) != 9
        or coded(query)
        or query.schema_version != ref.schema_version
        or query.probe_pack_version != ref.probe_pack_version
        or query.sampling_settings != ref.sampling_settings
        or not _usable(query)
        or not _usable(ref)
        or (
            not coded(ref)
            and (
                ref.source != "user"
                or not ref.content_sha256
                or _compute_profile_sha256(ref) != ref.content_sha256
            )
        )
    ):
        return False
    shared, exact = tokenizer_agreement(query, ref)
    return shared >= 10 and shared == exact


def prompt_shift(query: FingerprintProfile, ref: FingerprintProfile) -> dict | None:
    """Compare the declaration alone. Counts, task coverage and settings can only veto."""
    if not _comparable(query, ref):
        return None
    rows = align(ref, query).single_token
    values = {k: _prompt_p(query.single_token[k].counts, rows[k].counts) for k in STANDARD}
    choices = _bound([values[k] for k in CHOICES], 2)
    other = _bound([values[k] for k in OTHER], 2)
    all_six = _bound(list(values.values()), 6)
    # A single response reused ten times can look decisive. Keep the original
    # multiplicity penalty even when treating all such prompts as uninformative.
    varying = max(
        _bound([values[k] if len(query.single_token[k].counts) > 1 else 1.0 for k in group], 1)
        for group in (CHOICES, OTHER)
    )
    return {
        "choice_bound": choices,
        "other_bound": other,
        "six_bound": all_six,
        "varying_bound": varying,
        "triggered": choices <= 0.01 and other <= 0.01 and all_six <= 0.05 and varying <= 0.05,
        "same_samples": True,
        "reference": "signed" if coded(ref) else "local",
    }


def attach_prompt_shift(
    report: VerificationReport, query: FingerprintProfile, ref: FingerprintProfile
) -> None:
    """Keep a boundary recheck separate from escalation. Never assign a model or raise confidence."""
    info = report.reference_info
    if (
        report.mode != "registry"
        or report.verdict not in ("SUSPICIOUS_MODIFIED", "VERIFIED_GENUINE")
        or report.similarity_status != "measured"
        or info.get("sampling_mismatch") is not False
        or info.get("metering_review")
        or info.get("count_conflict")
        or info.get("task_routing", {}).get("status") == "review"
    ):
        return
    layer = next((x for x in report.layers if x.name == "single_token"), None)
    if not layer or not layer.available:
        return
    short = layer.details
    p, excess = short.get("permutation_p"), short.get("excess_jsd")
    if (
        not short.get("sufficient_data")
        or short.get("paired_answers") != 180
        or short.get("template_suspect")
        or short.get("within_scan", {}).get("suspect")
        or short.get("reference_window", {}).get("suspect")
        or type(p) not in (int, float)
        or not 0 < p <= 0.005
        or type(excess) not in (int, float)
        or not 0.04 <= excess <= 1.0
    ):
        return
    if report.verdict == "VERIFIED_GENUINE":
        if (
            layer.status == "pass"
            and p > 0.002
            and short.get("n_permutations") == 9999
            and short.get("routing", {}).get("available")
            and _comparable(query, ref)
        ):
            _recheck_boundary(report, query, ref, p)
        return
    if layer.status != "fail" or p > 0.002 or excess < 0.06:
        return
    check = prompt_shift(query, ref)
    if not check:
        return
    info["prompt_shift"] = {**check, "original_verdict": report.verdict}
    if not check["triggered"]:
        return
    report.verdict = "FAKE_SPOOFED"
    report.summary_zh = (
        "两组短答均明显偏离声明基准，疑似换模。数字与选择题、其余题目各有多道题发生偏移。"
        "复算使用同批回答，无法确认实际型号。请核对版本、系统提示词和缓存并独立复测。 "
        + report.summary_zh
    )
    report.summary_en = (
        "Both short-answer groups show substantial shifts from the claim. Possible substitution. "
        "This reuses the same responses and cannot identify the actual model. "
        "Check the version, system prompt and caching, then retest independently. "
        + report.summary_en
    )


def _recheck_boundary(
    report: VerificationReport, query: FingerprintProfile, ref: FingerprintProfile, initial: float
) -> None:
    """One higher-precision comparison can request fresh observations, never flag substitution."""
    result = compare_single_token_profiles(
        query.single_token, ref.single_token, n_permutations=99_999, seed=1427
    )
    p, excess = result.get("permutation_p"), result.get("excess_jsd")
    if (
        not result.get("sufficient_data")
        or result.get("paired_answers") != 180
        or type(p) not in (int, float)
        or not 0 < p <= 1
        or type(excess) not in (int, float)
        or not -1 <= excess <= 1
    ):
        return
    review = p <= 0.002 and excess >= 0.04
    report.reference_info["boundary_recheck"] = {
        "initial_p": initial,
        "refined_p": p,
        "refined_excess": excess,
        "permutations": 99_999,
        "seed": 1427,
        "review": review,
        "original_verdict": report.verdict,
        "same_samples": True,
    }
    zh = f"短答检验接近复测门槛。同批样本做 99,999 次置换复算，p 从 {initial:.4g} 变为 {p:.4g}。"
    en = f"Near the short-answer cutoff. With 99,999 permutations of the same sample, p changed from {initial:.4g} to {p:.4g}. "
    if review:
        report.verdict = "SUSPICIOUS_MODIFIED"
        report.confidence = 0.0
        report.summary_zh = zh + "复算达到复测条件，请用新样本复核。无法据此判断换模。"
        report.summary_en = (
            en + "The result warrants a fresh sample. This cannot establish substitution."
        )
    else:
        report.summary_zh += " " + zh + "复算未达到复测门槛。"
        report.summary_en += " " + en + "The retest threshold was not reached."
