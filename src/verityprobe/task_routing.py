"""Compare task groups with the short-answer reference without inferring a long-task ID."""

from __future__ import annotations

import math
from collections import defaultdict

from verityprobe.coded import CodedRow, coded
from verityprobe.models import FingerprintProfile, LLMResponse, VerificationReport
from verityprobe.probes.hard_probes import get_hard_probes_for_depth
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.sibling import sibling_check
from verityprobe.stats import compare_stylometry_profiles, sampling_settings_differ
from verityprobe.task_coverage import (
    BEHAVIOR_IDS,
    MIN_BEHAVIOR,
    MIN_HARD,
    completed_behavior,
    task_coverage,
)
from verityprobe.task_panel import RoundSet, compare_panel, shared_ids


def _positive(value: object) -> bool:
    return type(value) is int and 0 < value <= 10_000_000


class TaskObservations:
    """Retain no response bodies, request IDs, or model names in the output."""

    def __init__(self, *, capture_panel: bool = False) -> None:
        self._rounds = RoundSet() if capture_panel else None
        self._items = {}
        self._names: dict[str, set[str]] = defaultdict(set)
        self._ids: dict[str, set[str]] = defaultdict(set)
        self._counts: dict[str, int] = defaultdict(int)
        self._behavior_tokens: dict[str, int] = {}

    def add(self, kind: str, pid: str, reply: LLMResponse) -> None:
        # Caller only supplies completed tasks and accepted short answers.
        if self._rounds is not None and kind in ("behavior", "hard"):
            try:
                self._items[pid] = self._rounds.add(pid, reply)
            except ValueError:
                # Reused response IDs or cross-task templates invalidate this entire panel.
                self._rounds = None
                self._items.clear()
        self._names[kind].add((reply.echoed_model or "").strip().casefold())
        self._ids[kind].add(pid)
        self._counts[kind] += 1
        if kind == "behavior" and _positive(reply.prompt_tokens):
            self._behavior_tokens[pid] = reply.prompt_tokens

    def summary(self) -> dict:
        def stable(kind, minimum):
            names = self._names[kind]
            return len(self._ids[kind]) >= minimum and len(names) == 1 and "" not in names

        shifts = {}
        for kind, minimum in (("behavior", MIN_BEHAVIOR), ("hard", MIN_HARD)):
            if self._counts["short"] >= 30 and stable("short", 6) and stable(kind, minimum):
                shifts[kind] = self._names[kind] != self._names["short"]
        result = {"echo_shift": shifts, "behavior_tokens": self._behavior_tokens.copy()}
        if self._rounds is not None:
            result["panel_items"] = self._items
        return result


# Engineering tolerance for variable metering overhead. These are deviations
# in paired count differences, not estimated model-tokenization error rates.
COUNT_JITTER = 24


def _count_shape(left: dict, right: dict, ids: set[str]) -> dict:
    """Can one framing offset explain all but one of the paired counts?

    Each observation gives an interval of plausible offsets. The maximum
    number of intersecting intervals is attained at a left endpoint.
    """
    intervals = []
    offsets = {}
    for k in sorted(ids & left.keys() & right.keys()):
        x, y = left[k], right[k]
        if not (_positive(x) and _positive(y)):
            continue
        offsets[k] = x - y
        slack = max(4, math.ceil(0.02 * max(x, y)))
        intervals.append((x - y - slack, x - y + slack))
    n = len(intervals)
    agreement = max(
        (sum(a <= edge <= b for a, b in intervals) for edge, _ in intervals),
        default=0,
    )
    # A single large context is meaningful only with at least two shorter
    # controls. Require the discrepancy relative to *each* possible offset.
    key = "long_context_multi_needle"
    # If all differences fit a single offset plus or minus COUNT_JITTER,
    # differences alone should not trigger a review, even with six tasks.
    beyond_jitter = n >= 3 and max(offsets.values()) - min(offsets.values()) > 2 * COUNT_JITTER
    context = False
    if key in offsets and beyond_jitter:
        limit = max(2 * COUNT_JITTER, 0.12 * max(left[key], right[key]))
        context = all(abs(offsets[key] - v) > limit for k, v in offsets.items() if k != key)
    return {
        "shared": n,
        "inconsistent": n - agreement,
        "shift": beyond_jitter and n - agreement >= 2,
        "context": context,
    }


def _same_tokenizer(q: FingerprintProfile, ref: FingerprintProfile) -> bool:
    a, b = q.tokenizer, ref.tokenizer
    common = a.deltas.keys() & b.deltas.keys() & TOKENIZER_PAYLOADS.keys()
    return bool(
        a.available
        and b.available
        and len(common) >= 10
        and _positive(a.baseline_prompt_tokens)
        and _positive(b.baseline_prompt_tokens)
        and all(
            _positive(a.deltas[k]) and _positive(b.deltas[k]) and a.deltas[k] == b.deltas[k]
            for k in common
        )
    )


def _hard_ids(profile: FingerprintProfile) -> set[str]:
    hard = profile.hard_probes
    if not hard.available:
        return set()
    valid = {p.probe_id for p in get_hard_probes_for_depth(profile.depth)}
    return {
        k
        for k, r in hard.results.items()
        if k in valid
        and k not in hard.excluded
        and k == r.probe_id
        and math.isfinite(r.score)
        and 0 <= r.score <= 1
    }


def _alternate_counts(ref, refs, values, ids, n):
    """Require a coherent match on every comparable input, without naming a provider.

    Only compare against other signed families from the same release. A high
    spread alone can result from dynamic system prompts on individual tasks.
    """

    def version(p):
        if not p.single_token or not all(isinstance(r, CodedRow) for r in p.single_token.values()):
            return None
        versions = {r._release_version for r in p.single_token.values()}
        return next(iter(versions)) if len(versions) == 1 else None

    release = version(ref)
    if not release or ref.source != "official" or ref.family == "unknown":
        return False
    for alt in refs:
        if (
            alt.family in ("unknown", ref.family)
            or alt.source != "official"
            or version(alt) != release
            or alt.probe_pack_version != ref.probe_pack_version
            or alt.schema_version != ref.schema_version
            or not task_coverage(alt)["sufficient"]
        ):
            continue
        other = {k: r.prompt_tokens for k, r in alt.hard_probes.results.items()}
        common = {
            k
            for k in ids & _hard_ids(alt)
            if _positive(values[0].get(k)) and _positive(values[1].get(k))
        }
        match = _count_shape(values[0], other, common)
        if (
            match["shared"] == n
            and match["inconsistent"] == 0
            and _count_shape(values[1], other, common)["shift"]
        ):
            return True
    return False


def _outcomes(q, near, far, kind, shared):
    """Count only decisive contrasts. Unknown checks never count as wrong."""
    opposite = matching = distinct = 0
    for k in sorted(shared):
        if kind == "behavior":
            x, a, b = (p.stylometry.checks.get(k) for p in (q, near, far))
            if {a, b} != {"pass", "fail"} or x not in ("pass", "fail"):
                continue
            opposite += int(x == b)
            matching += int(x == a)
        else:
            x, a, b = (p.hard_probes.results[k].score for p in (q, near, far))
            if abs(a - b) < 0.5:
                continue
            opposite += int(abs(x - b) <= 0.1)
            matching += int(abs(x - a) <= 0.1)
        distinct += 1
    return {"distinct": distinct, "opposite": opposite, "matching": matching}


def _style(q, near, far):
    # Whole-panel aggregates only. Never reconstruct a missing response from a snippet.
    panels = [p.stylometry for p in (q, near, far)]
    keys = panels[0].features.keys()
    if not keys or any(
        s.features.keys() != keys
        or any(not math.isfinite(v) or not 0 <= v <= 1.5 for v in s.features.values())
        for s in panels
    ):
        return None
    comparisons = [
        compare_stylometry_profiles(panels[i], panels[j]) for i, j in ((0, 1), (0, 2), (1, 2))
    ]
    if not all(c["available"] and c["same_tasks"] for c in comparisons):
        return None
    a, b, span = (c["distance"] for c in comparisons)
    # A single style vector is a descriptive clue even when the gap is large.
    return {
        "closer_to_other": span >= 0.15 and 2 * b < span < 2 * a,
        "reference_similarity": comparisons[0]["similarity"],
        "other_similarity": comparisons[1]["similarity"],
    }


def _peer(q, ref, refs, check):
    if not coded(ref) or not task_coverage(ref)["sufficient"] or not task_coverage(q)["sufficient"]:
        return None
    peers = [p for p in refs if p.family == ref.family and p.profile_id != ref.profile_id]
    if len(peers) != 1 or not coded(peers[0]) or not task_coverage(peers[0])["sufficient"]:
        return None
    peer = peers[0]
    if check is None:
        check = sibling_check(q, ref, refs, unstable=False)
    if (
        not check
        or not check.get("available")
        or check.get("reason") != "claim"
        or (
            check.get("other") != peer.model_id
            or check.get("claim") != ref.model_id
            or not 0.05 <= check.get("toward_other_p", 0) <= 1
        )
    ):
        return None
    return peer


def task_routing(
    query: FingerprintProfile,
    ref: FingerprintProfile,
    refs: list[FingerprintProfile],
    *,
    observed: dict | None = None,
    reference_observed: dict | None = None,
    check: dict | None = None,
    stable: bool = True,
) -> dict:
    """Look for a task-specific discrepancy. Do not assume a second provider or a replacement."""
    info = {
        "status": "limited",
        "reference": ref.model_id,
        "behavior": {"signals": []},
        "hard": {"signals": []},
    }
    if (
        not stable
        or query.schema_version != ref.schema_version
        or query.probe_pack_version != ref.probe_pack_version
        or sampling_settings_differ(query.sampling_settings, ref.sampling_settings)
        or any(
            p.protocol_dna.constant_template_suspect or p.protocol_dna.mixed_backend_suspect
            for p in (query, ref)
        )
    ):
        info["reason"] = "incomparable"
        return info
    observed = observed or {}
    reference_observed = reference_observed or {}
    counts_ok = _same_tokenizer(query, ref)
    info["tokenizer_aligned"] = counts_ok
    peer = _peer(query, ref, refs, check) if counts_ok else None
    if peer:
        info["alternative"] = peer.model_id
    groups = (query, ref)
    for kind, minimum in (("behavior", MIN_BEHAVIOR), ("hard", MIN_HARD)):
        item = info[kind]
        if kind == "behavior":
            ids = set(BEHAVIOR_IDS)
            for p in groups:
                ids &= completed_behavior(p.stylometry)
            values = [s.get("behavior_tokens", {}) for s in (observed, reference_observed)]
        else:
            ids = _hard_ids(query) & _hard_ids(ref)
            values = [
                {k: r.prompt_tokens for k, r in p.hard_probes.results.items()} for p in groups
            ]
        # V3 has its own full-answer inventory. The older base profile may lack
        # a task that was completed in all three new rounds.
        signals = item["signals"]
        if (
            peer
            and ref._task_panel
            and peer._task_panel
            and "panel_items" in observed
            and query.depth == "standard"
            and query.hard_probes.scoring_version == 2
            and query.sampling_settings == ref.sampling_settings == peer.sampling_settings
        ):
            near, far = ref._task_panel, peer._task_panel
            items = observed["panel_items"]
            panel = compare_panel(kind, items, near, far)
            # A variable prompt template can affect both style and correctness.
            # Keep this check separate from the existing V2 count signals.
            keys = shared_ids(near, far, kind)
            actual = {k: v.get("tokens") for k, v in items.items()}
            shapes = [
                _count_shape(actual, {k: p["tasks"][k]["tokens"] for k in keys}, keys)
                for p in (near, far)
            ]
            panel["paired_counts"] = shapes[0]["shared"]
            panel["count_shift"] = any(s["shift"] or s["context"] for s in shapes)
            if panel["count_shift"]:
                panel["clue"] = False
            item["panel"] = panel
            if panel["clue"]:
                signals.append("panel")
        item["completed"] = len(ids)
        item["counts"] = _count_shape(*values, ids)
        if len(ids) < minimum:
            item["status"] = "clue" if signals else "limited"
            continue
        if (
            observed.get("echo_shift", {}).get(kind) is True
            and reference_observed.get("echo_shift", {}).get(kind) is not True
        ):
            signals.append("metadata")
        if counts_ok and item["counts"]["context"]:
            signals.append("context")
        elif counts_ok and item["counts"]["shift"]:
            if kind == "hard" and _alternate_counts(
                ref, refs, values, ids, item["counts"]["shared"]
            ):
                signals.append("alternate_counts")
            else:
                signals.append("token_counts")
        if peer:
            if kind == "behavior":
                item["style"] = _style(query, ref, peer)
                if (item["style"] or {}).get("closer_to_other"):
                    signals.append("style")
                shared = ids & completed_behavior(peer.stylometry)
            else:
                shared = ids & _hard_ids(peer)
                if len({p.hard_probes.scoring_version for p in (*groups, peer)}) != 1:
                    shared = set()
            votes = _outcomes(query, ref, peer, kind, shared)
            item["outcomes"] = votes
            if votes["opposite"] and not votes["matching"]:
                signals.append("multiple_tasks" if votes["opposite"] >= 2 else "one_task")
        if any(s in signals for s in ("alternate_counts", "multiple_tasks", "context")) or (
            "token_counts" in signals and "metadata" in signals
        ):
            item["status"] = "review"
        elif signals:
            item["status"] = "clue"
        else:
            item["status"] = "limited"
    info["status"] = next(
        (
            s
            for s in ("review", "clue")
            if any(info[k].get("status") == s for k in ("behavior", "hard"))
        ),
        "limited",
    )
    return info


_MESSAGES = {
    "panel": (
        "多道题的特征更接近另一款的重复采样结果，文风或模板变化也可能造成这种现象",
        "Several tasks favor the other repeated reference. Style or template changes can also cause this",
    ),
    "metadata": (
        "响应中的模型标识与短答分组不同，可能是别名",
        "Reported model names differ from short answers, possibly due to aliases",
    ),
    "alternate_counts": (
        "多道题的输入计数规律偏离短答基准，与其他家族的签名统计吻合，仍需核对模板",
        "Input counts across tasks differ from the short-answer reference and fit another signed family. Check prompt templates",
    ),
    "token_counts": (
        "多道题的输入计数差异不能用固定开销解释",
        "A fixed overhead cannot explain several input count differences",
    ),
    "context": (
        "长上下文输入计数相对其他题显著偏移",
        "Long-context input counts shifted relative to the other tasks",
    ),
    "style": (
        "同题组文风更接近另一款，单凭文风无法确认",
        "Style on identical tasks is closer to the alternative, which alone is inconclusive",
    ),
    "one_task": (
        "仅一道题更接近另一款，可能是作答波动",
        "One task favors the alternative, possibly due to answer variability",
    ),
    "multiple_tasks": (
        "多道题一致偏向另一款，建议复测",
        "Several tasks favor the alternative. Retest",
    ),
}


def task_text(info: dict, *, english: bool = False) -> str:
    if info.get("reason") == "incomparable":
        return (
            "Unstable or incompatible evidence. No task routing judgment."
            if english
            else "样本不稳定或设置不可比，无法判断长题是否分流。"
        )
    lines = []
    for kind, zh, en in (("behavior", "行为题", "Behavior"), ("hard", "难题", "Hard tasks")):
        item = info[kind]
        messages = [_MESSAGES[s][int(english)] for s in item["signals"]]
        if not messages:
            messages = ["No reliable signal" if english else "没有可靠区分信号"]
        if panel := item.get("panel"):
            n = panel["shared"]
            votes = panel["scored"]
            repeated = panel["repeated"]
            if panel["count_shift"]:
                messages.append(
                    "Input counts shifted, so the repeated comparison was withheld"
                    if english
                    else "输入计数偏移，已暂停逐题判断"
                )
            else:
                messages.append(
                    f"Repeated references cover {n} tasks, {votes} stable scores favor the alternative, {repeated} skipped for identical repeats"
                    if english
                    else f"重复采样基准可比 {n} 题，{votes} 题的稳定得分差异偏向另一款，{repeated} 题因三次回答相同跳过"
                )
        count = panel["paired_counts"] if panel else item["counts"]["shared"]
        if english:
            lines.append(f"{en} ({count} paired input counts) — " + ". ".join(messages) + ".")
        else:
            lines.append(f"{zh}（{count} 组成对输入计数）" + "，".join(messages) + "。")
    if not info.get("tokenizer_aligned"):
        lines.append(
            "Token counts cannot be used for routing here."
            if english
            else "分词基线不足或不一致，未据此判断长题分流。"
        )
    return (" " if english else "").join(lines)


def attach_task_routing(report: VerificationReport, info: dict) -> None:
    """Record a separate diagnostic. No inferred long-task model ID or probability."""
    info["summary_zh"] = task_text(info)
    info["summary_en"] = task_text(info, english=True)
    report.reference_info["task_routing"] = info
    if info["status"] == "limited":
        return
    review = info["status"] == "review"
    zh = (
        "长题出现额外差异，建议按题复测。" if review else "长题存在弱线索，建议独立复测。"
    ) + "无法据此确认换模。"
    en = (
        "Task-specific discrepancies warrant a retest."
        if review
        else "A weak task-specific clue warrants retesting."
    ) + " This cannot establish substitution."
    if review and report.verdict == "VERIFIED_GENUINE" and report.mode != "identify":
        report.verdict = "SUSPICIOUS_MODIFIED"
        report.confidence = 0.0
        report.summary_zh = zh
        report.summary_en = en
    else:
        report.summary_zh += " " + zh
        report.summary_en += " " + en
