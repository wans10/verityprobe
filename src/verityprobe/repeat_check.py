"""A fresh second observation of an out-of-panel shift, without a model ID."""

from __future__ import annotations

import math

from verityprobe import answer_review
from verityprobe.coded import signed_version
from verityprobe.family_review import MAX_DISTANCE, MIN_GAP, _complete
from verityprobe.fixed_contrast import _peer_tails
from verityprobe.models import FingerprintProfile
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.review_panel import _distance
from verityprobe.routing import Answers
from verityprobe.settings_review import _different_counts
from verityprobe.sibling import STANDARD
from verityprobe.within_provider import _records, _tail

EXTRA = 193


def _clean(q: FingerprintProfile, stats: dict, *, first: bool) -> bool:
    w = stats.get("within_scan") or {}
    return (
        _complete(q, require_tasks=first)
        and signed_version(q) is None
        and stats.get("total_calls") == (203 if first else EXTRA)
        and stats.get("usable_answers") == 180
        and all(stats.get(k) == 0 for k in ("error_count", "empty_count", "rejected_answers"))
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
    varied = frozenset(k for k in STANDARD if len(a[k].counts) > 1)
    if len(varied) < 6 or min(len(varied & g) for g in (CHOICES, OTHER)) < 2:
        return "variation"
    for p in refs:
        b = answer_review._rows(p)
        if not b or not _far(a, b, varied):
            return "reference"
    return "eligible"


def _advantage(a: Answers, b: Answers, refs: list[FingerprintProfile]) -> bool:
    close, js, tv = _distance(a, b)
    if not 0 < close <= MAX_DISTANCE:
        return False
    for p in refs:
        ref = answer_review._rows(p)
        if not ref:
            return False
        far, x, y = _distance(a, ref)
        if not far - close >= MIN_GAP:
            return False
        for other, near in ((x, js), (y, tv)):
            gaps = {k: other[k] - near[k] for k in STANDARD}
            # Discard the two most favorable prompts in each group separately.
            if any(
                math.fsum(sorted(gaps[k] for k in group)[:-2]) <= 1e-12
                for group in (CHOICES, OTHER)
            ):
                return False
    return True


def compare(
    first: FingerprintProfile,
    second: FingerprintProfile,
    stats: dict,
    refs: list[FingerprintProfile],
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
    if sum(a[k].counts != b[k].counts for k in STANDARD) < 3:
        return "replay"
    upper, lower = _peer_tails(a, b)
    if not 0.01 <= lower <= 1:
        return "replay"
    if not 0.01 <= upper <= 1 or any(
        not 0.01 <= _tail(_records(a, b), g) <= 1 for g in (CHOICES, OTHER)
    ):
        return "shift"
    decision = screen(second, stats, refs, first=False)
    if decision != "eligible":
        return decision
    if not _advantage(a, b, refs) or not _advantage(b, a, refs):
        return "margin"
    return "replicated"
