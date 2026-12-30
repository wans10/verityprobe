"""An answer-only reason to repeat a scan, without using any usage fields."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations

from verityprobe import review_panel
from verityprobe.coded import CodedRow, answer_code, coded
from verityprobe.library import BUNDLED, LibraryError, decode_release
from verityprobe.models import PROBE_PACK_VERSION, FingerprintProfile, VerificationReport
from verityprobe.probe_quality import consistent_row
from verityprobe.probes.single_token import normalize_single_token_answer
from verityprobe.prompt_shift import CHOICES, OTHER
from verityprobe.sibling import STANDARD
from verityprobe.within_provider import _records, _tail


@dataclass(frozen=True)
class Review:
    status: str
    reason: str
    checked: int = 0
    corroboration: str | None = None


def _rows(sample: FingerprintProfile, *, missing: str | None = None) -> dict | None:
    """Use the same alphabet for observed answers and private coded replays."""
    if (
        sample.provider == "mock"
        or sample.source == "demo"
        or sample.depth != "standard"
        or sample.probe_pack_version != PROBE_PACK_VERSION
        or sample.schema_version != "1.0"
        or sample.protocol_dna.constant_template_suspect
        or sample.protocol_dna.mixed_backend_suspect
        or sample.single_token.keys() != STANDARD
    ):
        return None
    encoded = coded(sample)
    rows = {}
    for k, row in sample.single_token.items():
        if (
            not consistent_row(k, row)
            or row.total_trials != 10
            or row.error_count != int(k == missing)
            or sum(row.counts.values()) != 10 - int(k == missing)
            or isinstance(row, CodedRow) != encoded
        ):
            return None
        if k == missing:
            # Exclude the entire question, including all nine observed replies.
            continue
        if encoded:
            if any(not re.fullmatch(r"~[a-f0-9]{64}", v) for v in row.counts):
                return None
            rows[k] = row
        else:
            if any(normalize_single_token_answer(k, v) != v for v in row.counts):
                return None
            rows[k] = CodedRow(
                probe_id=k,
                total_trials=10,
                counts={answer_code(k, v): n for v, n in row.counts.items()},
            )
    return rows


def _separated(table, varied, *, keys: frozenset[str] = STANDARD) -> str:
    """Any single failed condition vetoes the review. Never pool correlated tests."""
    for group, limit, reason in (
        (keys, 0.001, "overall"),
        (CHOICES & keys, 0.01, "choices"),
        (OTHER & keys, 0.01, "other"),
        (varied & keys, 0.01, "varying"),
    ):
        if not 0 < _tail(table, group) <= limit:
            return reason
    # Test every pair of deletions from the retained questions.
    for pair in combinations(sorted(keys), 2):
        if not 0 < _tail(table, keys.difference(pair)) <= 0.01:
            return "two_omitted"
    return ""


def _review(sample, declared, refs):
    claim = next((p for p in refs if p.model_id == declared), None)
    if claim is None:
        return Review("unavailable", "unsupported_claim")
    group = [p for p in refs if p.family == claim.family]
    if len(group) != 4 or len({p.model_id for p in group}) != 4:
        return Review("unavailable", "reference_panel")
    rows = _rows(sample)
    if not rows:
        return Review("unavailable", "incomplete")
    varied = frozenset(k for k in STANDARD if len(rows[k].counts) > 1)
    if len(varied) < 6 or min(len(varied & g) for g in (CHOICES, OTHER)) < 2:
        return Review("unavailable", "low_variation")
    # Visit the declared reference first. A close match to any sibling vetoes the lead.
    for index, ref in enumerate(
        sorted(group, key=lambda p: (p.model_id != declared, p.model_id)), 1
    ):
        b = _rows(ref)
        if not b:
            return Review("unavailable", "reference_panel")
        reason = _separated(_records(rows, b), varied)
        if reason:
            return Review("no_signal", reason, index)
    return Review("retest", "outside_reference_group", 4)


def review(
    sample: FingerprintProfile, declared: str, *, stable: bool, local_controls: bool = False
) -> Review:
    """Check a claim using only the bundled, verified panel, with no identity prediction."""
    if stable is not True:
        return Review("unavailable", "stability")
    try:
        release = decode_release(BUNDLED.with_name("library-expanded-v1.json").read_bytes())
    except (LibraryError, OSError):
        return Review("unavailable", "reference_panel")
    if release.version != 3 or len(release.profiles) != 12:
        return Review("unavailable", "reference_panel")
    result = _review(sample, declared, release.profiles)
    if local_controls is not True or result.status != "retest":
        return result
    # Use the same verified snapshot and encoded vocabulary for both comparisons.
    rows = _rows(sample)
    refs = [_rows(ref) for ref in release.profiles]
    support = "unavailable"
    if rows and all(refs):
        support = review_panel.corroborate(rows, refs)
    return Review(result.status, result.reason, result.checked, support)


def attach_answer_review(report: VerificationReport, sample: FingerprintProfile) -> None:
    """Explain a retest only. No effect on ranking, confidence, score or verdict."""
    info = report.reference_info
    if (
        report.mode != "registry"
        or not info.get("direct_check")
        or info.get("library_version") != 3
        or info.get("matched_settings") is not True
        or not isinstance(info.get("model_id"), str)
        or sample.model_id != report.claimed_model
        or info.get("sampling_mismatch") is not False
        or info.get("sampling_settings") != sample.sampling_settings
        or report.probe_stats.get("depth") != "standard"
        or coded(sample)
        or "answer_review" in info
    ):
        return
    stability = report.probe_stats.get("within_scan") or {}
    stable = (
        stability.get("available") is True
        and stability.get("suspect") is False
        and report.probe_stats.get("usable_answers") == 180
        and info.get("task_routing", {}).get("status") != "review"
    )
    # The wire ID can be an arbitrary gateway alias. The engine has already
    # bound the explicit declaration to this exact signed reference.
    outcome = review(sample, info["model_id"], stable=stable, local_controls=True)
    info["answer_review"] = {
        "status": outcome.status,
        "reason": outcome.reason,
        "same_samples": True,
        "uses_billing_counts": False,
        "changes_verdict": False,
    }
    if outcome.status == "retest":
        info["answer_review"]["corroboration"] = outcome.corroboration
        report.summary_zh += (
            " 短答分布偏离声明厂商的四份参考。去掉任意两题后差异仍存在。"
            "请对齐设置独立复测。此提示复用本批回答，未使用接口用量，无法确认替代来源。"
        )
        report.summary_en += (
            " Short answers differed from all four references for the declared provider, even after omitting any two prompts."
            " Repeat independently with matched settings. This check reuses answers, ignores token counts and cannot identify the source."
        )
