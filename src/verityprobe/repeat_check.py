"""A fresh second observation of an out-of-panel shift, without a model ID."""

from __future__ import annotations

import math

from verityprobe import answer_review, review_panel
from verityprobe.coded import signed_version, valid_output_controls
from verityprobe.family_review import MAX_DISTANCE, MIN_GAP, _complete
from verityprobe.fixed_contrast import _peer_tails
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.review_panel import _distance
from verityprobe.routing import Answers, recorded_decoding
from verityprobe.settings_review import _different_counts
from verityprobe.sibling import STANDARD
from verityprobe.task_coverage import task_coverage
from verityprobe.within_provider import _records, _tail

EXTRA = 193
OPEN_WORDS = frozenset({"color_en", "animal_en", "fruit_en"})


def _clean(q: FingerprintProfile, stats: dict, *, first: bool, missing: str | None = None) -> bool:
    w = stats.get("within_scan") or {}
    if missing is None:
        if not _complete(q, require_tasks=first):
            return False
    elif (
        missing not in OPEN_WORDS
        or not recorded_decoding(q.sampling_settings)
        or not valid_output_controls(q.sampling_settings)
        or (first and not task_coverage(q)["sufficient"])
        or missing_prompt(stats) != missing
        or not answer_review._rows(q, missing=missing)
    ):
        return False
    return (
        signed_version(q) is None
        and stats.get("total_calls") == (203 if first else EXTRA)
        and stats.get("usable_answers") == 180 - int(missing is not None)
        and stats.get("rejected_answers") == int(missing is not None)
        and all(stats.get(k) == 0 for k in ("error_count", "empty_count"))
        and not stats.get("tokenizer_truncation")
        and not stats.get("duplicate_response")
        and w.get("available") is True
        and w.get("suspect") is False
        and q.sampling_settings == stats.get("sampling_settings")
        and q.sampling_settings.get("api_mode")
        in ("responses", "chat_completions", "generateContent")
        and q.sampling_settings.get("reasoning_effort") in (None, "none")
        and 16 <= q.sampling_settings.get("min_tokens_single", 0) <= 256
    )


def _far(rows: Answers, ref: Answers, varied: frozenset[str]) -> bool:
    # Check both groups, variable prompts and the full test after any two deletions.
    table = _records(rows, ref)
    return not answer_review._separated(table, varied)


def _separate_panel(a: Answers, refs: list[FingerprintProfile]) -> str:
    """Apply all original separation tests, including both groups and every deletion."""
    varied = frozenset(k for k in STANDARD if len(a[k].counts) > 1)
    if len(varied) < 6 or min(len(varied & g) for g in (CHOICES, OTHER)) < 2:
        return "variation"
    for p in refs:
        b = answer_review._rows(p)
        if not b or not _far(a, b, varied):
            return "reference"
    return "eligible"


def screen(
    q: FingerprintProfile, stats: dict, refs: list[FingerprintProfile], *, first: bool
) -> str:
    """Only the previously authenticated V3 panel is supplied by the engine."""
    if not _clean(q, stats, first=first):
        return "quality"
    if not _different_counts(q, refs):
        return "meter"
    a = answer_review._rows(q)
    if not a:
        return "quality"
    return _separate_panel(a, refs)


def _margin_failure(a: Answers, b: Answers, refs: list[FingerprintProfile]) -> str | None:
    """Return the first veto without exposing a reference, an answer or a score."""
    close, js, tv = _distance(a, b)
    if not 0 < close <= MAX_DISTANCE:
        return "round_distance"
    for p in refs:
        ref = answer_review._rows(p)
        if not ref:
            return "reference_data"
        far, x, y = _distance(a, ref)
        if not far - close >= MIN_GAP:
            return "reference_gap"
        for other, near in ((x, js), (y, tv)):
            gaps = {k: other[k] - near[k] for k in STANDARD}
            # Discard the two most favorable prompts in each group separately.
            for group, code in ((CHOICES, "choices_omission"), (OTHER, "other_omission")):
                if math.fsum(sorted(gaps[k] for k in group)[:-2]) <= 1e-12:
                    return code
    return None


def _supports_retest(
    a: Answers, b: Answers, refs: list[FingerprintProfile], *, keys: frozenset[str] = STANDARD
) -> bool:
    """Compare complete rows in both directions. A lead cannot change a verdict."""
    if len(refs) != 12 or len({r.model_id for r in refs}) != 12:
        return False
    close, js, tv = _distance(a, b, keys=keys)
    if not 0 < close <= MAX_DISTANCE:
        return False
    for p in refs:
        ref = answer_review._rows(p)
        if not ref:
            return False
        for sample in (a, b):
            far, x, y = _distance(sample, ref, keys=keys)
            if not far - close >= MIN_GAP:
                return False
            for other, near, is_js in ((x, js, True), (y, tv, False)):
                gaps = {k: other[k] - near[k] for k in keys}
                # Removing the two largest gaps gives the worst over all pairs.
                retained = math.fsum(sorted(gaps.values())[:-2])
                if not retained > 1e-12 or (is_js and not retained / (len(gaps) - 2) >= MIN_GAP):
                    return False
                for group in (CHOICES, OTHER):
                    if not math.fsum(sorted(gaps[k] for k in group & keys)[:-1]) > 1e-12:
                        return False
    return True


def _peer_failure(a: Answers, b: Answers) -> str | None:
    if sum(a[k].counts != b[k].counts for k in STANDARD) < 3:
        return "replay"
    upper, lower = _peer_tails(a, b)
    if not 0.01 <= lower <= 1:
        return "replay"
    table = _records(a, b)
    if not 0.01 <= upper <= 1 or any(not 0.01 <= _tail(table, g) <= 1 for g in (CHOICES, OTHER)):
        return "shift"
    return None


def control_support(
    first: FingerprintProfile, second: FingerprintProfile, refs: list[FingerprintProfile]
) -> bool:
    """Additional evidence for an existing complete retest lead. Never a verdict.

    The caller already checked the two rounds against one another and all
    signed references. Re-evaluate both against one pinned control snapshot.
    No row, index, model name, distance or count leaves this function.
    """
    deltas = first.tokenizer.deltas
    if (
        not review_panel.valid_deltas(deltas)
        or not review_panel.valid_deltas(second.tokenizer.deltas)
        or second.tokenizer.deltas != deltas
        or first.sampling_settings != second.sampling_settings
        or first.provider != second.provider
        or first.model_id != second.model_id
        or len(refs) != 12
        or len({r.model_id for r in refs}) != 12
        or any(signed_version(r) != 3 for r in refs)
    ):
        return False
    a, b = answer_review._rows(first), answer_review._rows(second)
    if not a or not b or _peer_failure(a, b):
        return False
    snapshot = review_panel._load_local()
    if isinstance(snapshot, str):
        return False
    panel, meters = snapshot
    if deltas not in meters:
        return False
    peer = panel[meters.index(deltas)]
    signed = [answer_review._rows(r) for r in refs]
    if not all(signed):
        return False
    for sample in (a, b):
        if (
            not review_panel._supports(sample, signed, panel, required=peer)
            or _peer_failure(sample, peer)
            or _margin_failure(sample, peer, refs)
            or _margin_failure(peer, sample, refs)
        ):
            return False
    return _separate_panel(peer, refs) == "eligible"


def compare(
    first: FingerprintProfile,
    second: FingerprintProfile,
    stats: dict,
    refs: list[FingerprintProfile],
    *,
    diagnostic: dict[str, str] | None = None,
) -> str:
    """The first scan has passed screen. Votes from one scan are never pooled."""
    if (
        first is second
        or first.model_id != second.model_id
        or first.provider != second.provider
        or first.sampling_settings != second.sampling_settings
    ):
        return "settings"
    if first.tokenizer.deltas != second.tokenizer.deltas:
        return "meter"
    if not _clean(second, stats, first=False):
        return "quality"
    a, b = answer_review._rows(first), answer_review._rows(second)
    if not a or not b:
        return "quality"
    failure = _peer_failure(a, b)
    if failure:
        return failure
    decision = screen(second, stats, refs, first=False)
    if decision != "eligible":
        return decision
    veto = _margin_failure(a, b, refs) or _margin_failure(b, a, refs)
    if veto is not None:
        if diagnostic is not None:
            diagnostic["detail"] = veto
            if veto in ("choices_omission", "other_omission") and _supports_retest(a, b, refs):
                diagnostic["review"] = "aligned_retest"
        return "margin"
    return "replicated"


def missing_prompt(stats: dict) -> str | None:
    """Only explicit evidence of one rejected multi-word reply can opt in."""
    rejected = stats.get("short_rejections")
    if (
        type(stats.get("usable_answers")) is not int
        or stats["usable_answers"] != 179
        or type(stats.get("rejected_answers")) is not int
        or stats["rejected_answers"] != 1
        or not isinstance(rejected, dict)
        or len(rejected) != 1
    ):
        return None
    key, counts = next(iter(rejected.items()))
    if (
        key not in OPEN_WORDS
        or counts != {"multiple_words": 1}
        or type(counts["multiple_words"]) is not int
    ):
        return None
    return key


def partial_candidate(report: VerificationReport) -> bool:
    """Keep the full-scan conflict and effect-size gates before any extra request."""
    info = report.reference_info
    short = next((layer for layer in report.layers if layer.name == "single_token"), None)
    if (
        info.get("settings_review", {}).get("reason") != "quality"
        or info.get("task_routing", {}).get("status") == "review"
        or info.get("count_conflict")
        or info.get("library_version") != 3
        or info.get("sampling_mismatch") is not True
        or report.similarity_status != "sampling_mismatch"
        or report.confidence != 0
        or not short
        or not short.available
        or short.status != "fail"
        or short.details.get("sufficient_data") is not True
        or short.details.get("paired_answers") != 179
    ):
        return False
    p = short.details.get("permutation_p")
    excess = short.details.get("excess_jsd")
    return (
        type(p) in (int, float)
        and 0 < p <= 0.002
        and type(excess) in (int, float)
        and 0.06 <= excess <= 1
    )


def retained_screen(
    q: FingerprintProfile, stats: dict, refs: list[FingerprintProfile], omitted: str, *, first: bool
) -> str:
    """Test the 17 complete questions against each member of the authenticated panel."""
    missing = missing_prompt(stats)
    if (
        omitted not in OPEN_WORDS
        or (missing is not None and missing != omitted)
        or (missing is None and stats.get("short_rejections"))
        or not _clean(q, stats, first=first, missing=missing)
        or len(refs) != 12
        or len({r.model_id for r in refs}) != 12
        or any(signed_version(r) != 3 for r in refs)
    ):
        return "quality"
    if not _different_counts(q, refs):
        return "meter"
    rows = answer_review._rows(q, missing=missing)
    if not rows:
        return "quality"
    keys = STANDARD - {omitted}
    varied = frozenset(k for k in keys if len(rows[k].counts) > 1)
    if len(varied) < 6 or min(len(group & varied) for group in (CHOICES, OTHER)) < 2:
        return "variation"
    for p in refs:
        ref = answer_review._rows(p)
        if not ref or answer_review._separated(_records(rows, ref, keys=keys), varied, keys=keys):
            return "reference"
    return "eligible"


def retained_review(
    first: FingerprintProfile,
    second: FingerprintProfile,
    first_stats: dict,
    second_stats: dict,
    refs: list[FingerprintProfile],
) -> str:
    """Never return 'replicated' on a partial pair, even if every test passes."""
    left, right = missing_prompt(first_stats), missing_prompt(second_stats)
    omitted = left or right
    if not omitted or (left and right):
        return "quality"
    if (
        first is second
        or first.provider != second.provider
        or first.model_id != second.model_id
        or first.sampling_settings != second.sampling_settings
    ):
        return "settings"
    if first.tokenizer.deltas != second.tokenizer.deltas:
        return "meter"
    for q, stats, initial in ((first, first_stats, True), (second, second_stats, False)):
        reason = retained_screen(q, stats, refs, omitted, first=initial)
        if reason != "eligible":
            return reason
    a = answer_review._rows(first, missing=left)
    b = answer_review._rows(second, missing=right)
    keys = STANDARD - {omitted}
    if not a or not b or sum(a[k].counts != b[k].counts for k in keys) < 3:
        return "replay"
    upper, lower = _peer_tails(a, b, keys=keys)
    if not 0.01 <= lower <= 1:
        return "replay"
    table = _records(a, b, keys=keys)
    if not 0.01 <= upper <= 1 or any(
        not 0.01 <= _tail(table, keys & group) <= 1 for group in (CHOICES, OTHER)
    ):
        return "shift"
    return "partial_retest" if _supports_retest(a, b, refs, keys=keys) else "margin"
