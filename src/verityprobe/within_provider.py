"""A declaration-only exact test for diffuse shifts within signed V3 families.

Condition on each question's pooled frequencies. No rival enters the test
statistic or the null distribution. Peer comparisons can only veto an alert.
"""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from itertools import combinations

from verityprobe.coded import coded
from verityprobe.cross_provider import _original_panel
from verityprobe.directional_shift import _alternatives
from verityprobe.family_review import MAX_DISTANCE, _panel
from verityprobe.models import FingerprintProfile, LayerScore, VerificationReport
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.prompt_shift import CHOICES, OTHER, TOTAL, N
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD, tokenizer_agreement
from verityprobe.stats import jensen_shannon_divergence
from verityprobe.task_coverage import task_coverage


@lru_cache(maxsize=1024)
def _histogram(pooled: tuple[int, ...], left: int = N, right: int = N) -> tuple[int, ...]:
    """Multiplicity of 10 × TV over all allocations of these pooled counts."""
    if (
        type(left) is not int or type(right) is not int
        or (left, right) not in ((10, 10), (5, 10), (5, 5))
        or any(type(c) is not int or c <= 0 for c in pooled)
        or sum(pooled) != left + right
    ):
        raise ValueError("invalid pooled frequencies")
    ways = {(0, 0): 1}
    for total in pooled:
        nxt = Counter()
        for (used, score), mass in ways.items():
            for draw in range(min(left - used, total) + 1):
                delta = (N // left) * draw - (N // right) * (total - draw)
                nxt[used + draw, score + max(0, delta)] += mass * math.comb(total, draw)
        ways = nxt
    hist = tuple(ways.get((left, s), 0) for s in range(N + 1))
    if sum(hist) != (TOTAL if left == right == N else math.comb(left + right, left)):
        raise ArithmeticError("missing allocations")
    return hist


def _tv_count(a: dict[str, int], b: dict[str, int]) -> int:
    # For equal totals the positive part is half the L1 distance.
    return sum(max(0, n - b.get(k, 0)) for k, n in a.items())


def _tail(records: dict[str, tuple[int, tuple[int, ...]]], keys: frozenset[str]) -> float:
    """Convolve independent within-question assignments and include the observed tie."""
    observed = 0
    ways = [1]
    for k in sorted(keys):
        score, hist = records[k]
        observed += score
        nxt = [0] * (len(ways) + N)
        for shift, count in enumerate(hist):
            if count:
                for pos, mass in enumerate(ways):
                    nxt[pos + shift] += mass * count
        ways = nxt
    return sum(ways[observed:]) / sum(ways)


def _records(
    query: Answers, claim: Answers, *, keys: frozenset[str] = STANDARD
) -> dict[str, tuple[int, tuple[int, ...]]]:
    rows = {}
    for k in keys:
        a, b = query[k].counts, claim[k].counts
        pool = tuple(sorted((Counter(a) + Counter(b)).values()))
        rows[k] = (_tv_count(a, b), _histogram(pool))
    return rows


def _shift(query: Answers, claim: Answers, varying: frozenset[str]) -> dict:
    rows = _records(query, claim)
    return {
        "overall_p": _tail(rows, STANDARD),
        "choice_p": _tail(rows, CHOICES),
        "other_p": _tail(rows, OTHER),
        "worst_deletion_p": max(_tail(rows, g - {k}) for g in (CHOICES, OTHER) for k in g),
        "varying_p": _tail(rows, varying),
        "varying_prompts": len(varying),
    }


def _passes(stats: dict) -> bool:
    limits = {
        "overall_p": 0.001,
        "choice_p": 0.01,
        "other_p": 0.01,
        "worst_deletion_p": 0.05,
        "varying_p": 0.01,
    }
    return all(
        type(stats.get(k)) in (float, int) and 0 < stats[k] <= limit for k, limit in limits.items()
    )


def _distance_gaps(
    query: Answers, claim: Answers, peer: Answers
) -> tuple[dict[str, float], dict[str, int]] | None:
    js, tv = {}, {}
    distances = []
    for k in STANDARD:
        a, b, c = query[k].counts, claim[k].counts, peer[k].counts
        near = jensen_shannon_divergence(a, c)
        distances.append(near)
        js[k] = jensen_shannon_divergence(a, b) - near
        tv[k] = _tv_count(a, b) - _tv_count(a, c)
    if math.fsum(distances) / len(STANDARD) > MAX_DISTANCE:
        return None
    return js, tv


def _peer_support(query: Answers, claim: Answers, peer: Answers, varying: frozenset[str]) -> bool:
    """Require a single peer to beat the claim across both groups and both metrics."""
    gaps_by_metric = _distance_gaps(query, claim, peer)
    if gaps_by_metric is None:
        return False
    js, tv = gaps_by_metric
    for group in (CHOICES, OTHER):
        for delta in (js, tv):
            gaps = [delta[k] for k in group]
            if (
                math.fsum(gaps) - max(gaps) <= 1e-12
                or math.fsum(delta[k] for k in group & varying) <= 1e-12
            ):
                return False
    return True


def _check(
    query: FingerprintProfile, claim: FingerprintProfile, candidates: list[FingerprintProfile]
) -> dict | None:
    refs = _panel(candidates, claim)
    observed = (query, *(p for p in candidates if not coded(p)))
    if not _original_panel(refs, observed):
        return None
    peers = _alternatives(query, claim, candidates)
    if len(peers) != 3 or tokenizer_agreement(query, claim, *peers) != (12, 12):
        return None
    rows = query.single_token
    varying = frozenset(k for k in STANDARD if len(rows[k].counts) > 1)
    if len(varying) < 6 or min(len(varying & group) for group in (CHOICES, OTHER)) < 2:
        return None
    if any(sum(rows[k].counts != p.single_token[k].counts for k in STANDARD) < 2 for p in refs):
        return None
    stats = _shift(rows, claim.single_token, varying)
    # No score is selected across peers. The exact null test only sees the
    # specified claim. The direction and caching checks are conservative vetoes.
    supported = _passes(stats) and any(
        _peer_support(rows, claim.single_token, peer.single_token, varying) for peer in peers
    )
    return {**stats, "triggered": supported, "same_samples": True}


def _eligible(report: VerificationReport, layer: LayerScore | None) -> bool:
    info = report.reference_info
    initial = info.get("prompt_shift")
    if (
        report.mode != "registry"
        or report.verdict != "SUSPICIOUS_MODIFIED"
        or report.similarity_status != "measured"
        or info.get("library_version") != 3
        or not isinstance(initial, dict)
        or initial.get("triggered") is not False
        or initial.get("same_samples") is not True
        or initial.get("reference") != "signed"
        or initial.get("original_verdict") != report.verdict
        or info.get("sampling_mismatch") is not False
        or any(
            info.get(k)
            for k in (
                "boundary_recheck",
                "metering_review",
                "count_conflict",
                "directional_shift",
                "sibling_retest",
                "claim_check",
            )
        )
        or info.get("task_routing", {}).get("status") == "review"
    ):
        return False
    if not layer or not layer.available or layer.status != "fail":
        return False
    short = layer.details
    p, excess = short.get("permutation_p"), short.get("excess_jsd")
    return bool(
        short.get("sufficient_data")
        and short.get("paired_answers") == 180
        and not short.get("within_scan", {}).get("suspect")
        and not short.get("reference_window", {}).get("suspect")
        and not short.get("template_suspect")
        and type(p) in (float, int)
        and 0 < p <= 0.002
        and type(excess) in (float, int)
        and 0.06 <= excess <= 1
    )


def attach_within_provider(
    report: VerificationReport,
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    """Check unresolved full V3 comparisons. Never change scores or attribution."""
    layer = next((s for s in report.layers if s.name == "single_token"), None)
    if not _eligible(report, layer):
        return
    info = report.reference_info
    check = _check(query, claim, candidates)
    if check is None:
        return
    info["within_provider"] = {**check, "original_verdict": report.verdict}
    if not check["triggered"]:
        return
    report.verdict = "FAKE_SPOOFED"
    report.summary_zh = (
        "两组短答均偏离声明型号，疑似同厂商换模。分别去掉任意一题后，两组偏移仍成立。"
        "同厂商库内有其他参考更接近这批回答，无法确定实际型号。"
        "复核沿用同一批样本，请核对版本、系统提示和缓存后独立复测。"
    )
    report.summary_en = (
        "Possible substitution within the declared provider. Both short-answer groups differ "
        "from the claim even after removing any one prompt. A reference from the same provider "
        "is closer, but the actual model remains unknown. This reuses the same sample. "
        "Check version, system instructions and caching before an independent retest."
    )


def _input_deltas(sample: FingerprintProfile) -> dict[str, int] | None:
    """Measure all four hard prompts relative to the actual tokenizer baseline."""
    hard = sample.hard_probes
    base = sample.tokenizer.baseline_prompt_tokens
    if (
        type(base) is not int
        or not 0 < base <= 10_000_000
        or not hard.available
        or hard.excluded
        or len(hard.results) != 4
    ):
        return None
    deltas = {}
    for key, item in hard.results.items():
        n = item.prompt_tokens
        if item.probe_id != key or type(n) is not int or not base < n <= 10_000_000:
            return None
        deltas[key] = n - base
    return deltas if len(set(deltas.values())) == 4 else None


def _metered_tasks(query: FingerprintProfile, group: list[FingerprintProfile]) -> int | None:
    """Never fill a missing value or treat a disagreement as missing."""
    if len(group) != 4:
        return None
    counts = query.tokenizer.deltas
    if not 11 <= len(counts) <= 12 or not counts.keys() <= TOKENIZER_PAYLOADS.keys():
        return None
    if any(p.tokenizer.deltas.keys() != TOKENIZER_PAYLOADS.keys() for p in group):
        return None
    if tokenizer_agreement(query, *group) != (len(counts), len(counts)):
        return None
    extra = _input_deltas(query)
    if not extra or any(_input_deltas(p) != extra for p in group):
        return None
    return len(counts)


def _two_deletions(query: Answers, claim: Answers) -> float:
    """Worst tail after omitting any two prompts from either nine-question group."""
    rows = _records(query, claim)
    return max(
        _tail(rows, g - {a, b}) for g in (CHOICES, OTHER) for a, b in combinations(sorted(g), 2)
    )


def _broad_preference(
    query: Answers, claim: Answers, peer: Answers, varying: frozenset[str]
) -> bool:
    """A peer must lead on both groups after every double deletion and on varied replies overall."""
    gaps_by_metric = _distance_gaps(query, claim, peer)
    if gaps_by_metric is None:
        return False
    js, tv = gaps_by_metric
    for delta in (js, tv):
        if math.fsum(delta[k] for k in varying) <= 1e-12:
            return False
        for g in (CHOICES, OTHER):
            if math.fsum(sorted(delta[k] for k in g)[:-2]) <= 1e-12:
                return False
    return True


def _broad_check(
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
    *,
    blockers: list[str] | None = None,
) -> dict | None:
    refs = _panel(candidates, claim)
    observed = (query, *(p for p in candidates if not coded(p)))
    if not _original_panel(refs, observed):
        return None
    peers = _alternatives(query, claim, candidates)
    count = _metered_tasks(query, [claim, *peers])
    if count is None:
        return None
    rows = query.single_token
    varying = frozenset(k for k in STANDARD if len(rows[k].counts) > 1)
    if len(varying) < 8 or min(len(varying & g) for g in (CHOICES, OTHER)) < 3:
        return None
    if any(sum(rows[k].counts != p.single_token[k].counts for k in STANDARD) < 2 for p in refs):
        return None
    stats = _shift(rows, claim.single_token, varying)
    if not _passes(stats) or max(stats[k] for k in ("choice_p", "other_p", "varying_p")) > 0.001:
        return None
    double = _two_deletions(rows, claim.single_token)
    if not 0 < double <= 0.01:
        if blockers is not None:
            blockers.append("sensitive")
        return None
    if not any(_broad_preference(rows, claim.single_token, p.single_token, varying) for p in peers):
        if blockers is not None:
            blockers.append("peer_direction")
        return None
    return {
        **stats,
        "two_deletion_p": double,
        "tokenizer_items": count,
        "hard_counts": 4,
        "same_samples": True,
        "original_verdict": "SUSPICIOUS_MODIFIED",
    }


def attach_retest_detail(
    report: VerificationReport,
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
    *,
    unstable: bool,
) -> None:
    """Explain unresolved same-provider cases and preserve all prior warnings."""
    info = report.reference_info
    if (
        report.mode != "registry"
        or report.verdict != "SUSPICIOUS_MODIFIED"
        or info.get("library_version") != 3
        or report.similarity_status != "measured"
        or info.get("sampling_mismatch") is not False
        or info.get("count_conflict")
        or info.get("metering_review")
        or query.depth != "standard"
        or query.sampling_settings != claim.sampling_settings
        or not coded(claim)
        or coded(query)
    ):
        return
    tasks = task_coverage(query)
    short = next((s for s in report.layers if s.name == "single_token"), None)
    if not short or not short.available or not short.details.get("sufficient_data"):
        return
    reasons = []
    zh = []
    en = []
    if not tasks["sufficient"]:
        reasons.append("tasks")
        a, b = tasks["behavior_completed"], tasks["hard_completed"]
        zh.append(f"完整行为题 {a}/6、难题 {b}/4，长题证据不足，请检查输出上限。")
        en.append(f"Only {a}/6 behavior and {b}/4 hard tasks completed. Check output limits.")
    if unstable or info.get("task_routing", {}).get("status") == "review":
        reasons.append("routing")
        zh.append("存在分流或不稳定提示，请分时复测。")
        en.append("Routing or stability concerns remain. Repeat at a different time.")
    initial = info.get("prompt_shift")
    six = initial.get("six_bound") if isinstance(initial, dict) else None
    if not reasons and _eligible(report, short) and type(six) in (float, int) and 0 < six <= 0.01:
        check = _broad_check(query, claim, candidates, blockers=reasons)
        if check:
            info["broad_shift"] = check
            report.verdict = "FAKE_SPOOFED"
            report.summary_zh = (
                "两组短答在各自去掉任意两题后仍偏离声明，疑似换模。"
                f"复核使用 {check['tokenizer_items']}/12 项分词增量和 4 道完整难题的输入计数。"
                "计数只用于核对可比性。复用同批回答，无法确定实际型号。请核对缓存和版本后独立复测。"
            )
            report.summary_en = (
                "Possible substitution. Both groups differ from the claim even after any two prompts are removed from either group. "
                f"Checked {check['tokenizer_items']}/12 tokenizer deltas and input counts for four completed hard tasks. "
                "Counts only check comparability. This reuses the same answers and cannot identify the actual model. Check caching and version, then retest independently."
            )
            return
    if "peer_direction" in reasons:
        zh.append("短答偏移明显，但没有一份同厂商参考能在删题复核中保持稳定优势。")
        en.append(
            "Short answers differ, but no same-provider reference retains a stable lead across the deletion checks."
        )
    if "sensitive" in reasons:
        zh.append("去掉两题后，至少一组的差异未达到要求，请用新样本复核。")
        en.append("At least one group did not pass after removing two prompts. Use a fresh sample.")
    if len(query.tokenizer.deltas) < 12:
        reasons.append("counts")
        zh.append(f"只记录了 {len(query.tokenizer.deltas)}/12 项分词增量，请核对用量返回。")
        en.append(
            f"Only {len(query.tokenizer.deltas)}/12 tokenizer deltas were recorded. Check usage reporting."
        )
    prior = info.get("within_provider")
    if not reasons and prior and not prior["triggered"] and prior["worst_deletion_p"] > 0.05:
        reasons.append("sensitive")
        zh.append("逐题删除后，至少一组的差异未达到要求，需用新样本复核。")
        en.append("At least one group did not pass after a prompt was removed. Use a fresh sample.")
    if not reasons and (short.status in ("pass", "warn") or info.get("boundary_recheck")):
        reasons.append("borderline")
        zh.append("短答差异未达到换模告警条件，请在相同设置下另取样本。")
        en.append(
            "Short-answer differences are below the alert threshold. Use a fresh sample with matched settings."
        )
    if reasons:
        info["retest_detail"] = {"reasons": reasons, "same_samples": True}
        report.summary_zh += " " + "".join(zh)
        report.summary_en += " " + " ".join(en)
