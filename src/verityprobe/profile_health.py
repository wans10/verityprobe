"""Offline checks for the built-in enrollment panels. No identity scores."""

from __future__ import annotations

from datetime import UTC, datetime

from verityprobe.coded import CodedRow
from verityprobe.models import PROBE_PACK_VERSION, FingerprintProfile
from verityprobe.probe_quality import consistent_row
from verityprobe.probes.single_token import (
    CONSTRAINED_PROBES,
    get_probes_for_depth,
    normalize_single_token_answer,
)
from verityprobe.routing import recorded_decoding
from verityprobe.schedule import reference_guard
from verityprobe.stats import compare_single_token_profiles
from verityprobe.task_coverage import task_coverage

REVIEW_DAYS = 30

# The two clients use the same explanation. Do not expose prompts or sample text.
REASONS = {
    "unsupported": ("题包或指纹格式不兼容", "Unsupported probe pack or file format"),
    "template": ("存在重复服务模板", "Repeated service messages"),
    "unstable": ("同题计数不稳定", "Unstable token counts"),
    "counts": ("题目、次数或答案格式异常", "Invalid prompts, counts or answer format"),
    "coverage": ("可用短答或题目不足", "Insufficient usable responses or prompts"),
    "controls": ("缺少有效的限定题", "No usable constrained prompt"),
    "diversity": ("回答缺少多样性", "Too little answer variation"),
    "usable": ("短答样本可用", "Usable short answers"),
}


def _age(profile: FingerprintProfile, now: datetime) -> int | None:
    if "created_at" not in profile.model_fields_set:
        return None
    try:
        created = datetime.fromisoformat(profile.created_at)
        if created.tzinfo is None or created > now:
            return None
        return (now - created).days
    except (ValueError, OverflowError):
        return None


def profile_health(profile: FingerprintProfile, *, now: datetime | None = None) -> dict:
    """Measure coverage against the declared depth, counting absent rows as missing."""
    prompts, repeats = get_probes_for_depth(profile.depth)
    expected = {p.probe_id for p in prompts}
    planned = len(prompts) * repeats
    good = usable = controls = comparable = 0
    distinct = set()
    supported = profile.probe_pack_version == PROBE_PACK_VERSION and profile.schema_version == "1.0"
    malformed = bool(profile.single_token.keys() - expected)
    for key in expected & profile.single_token.keys():
        row = profile.single_token[key]
        if not consistent_row(key, row) or row.total_trials > repeats:
            malformed = True
            continue
        valid = {
            token: n
            for token, n in row.counts.items()
            if isinstance(row, CodedRow) or normalize_single_token_answer(key, token) == token
        }
        if valid != row.counts:
            malformed = True
        n = sum(valid.values())
        good += n
        if n >= 3:
            usable += 1
            comparable += n
            controls += int(key in CONSTRAINED_PROBES)
            distinct.update(valid)

    if not supported:
        reason = "unsupported"
    elif profile.protocol_dna.constant_template_suspect:
        reason = "template"
    elif profile.protocol_dna.mixed_backend_suspect:
        reason = "unstable"
    elif malformed:
        reason = "counts"
    elif usable < 6 or comparable < 30 or comparable * 5 < 3 * planned:
        reason = "coverage"
    elif not controls:
        reason = "controls"
    elif len(distinct) < 3:
        reason = "diversity"
    else:
        reason = "usable"
    age = _age(profile, now or datetime.now(UTC))
    return {
        "usable": reason == "usable",
        "tasks": task_coverage(profile),
        "reason": reason,
        "zh": REASONS[reason][0],
        "en": REASONS[reason][1],
        "planned": planned if supported else None,
        "valid": good if supported else None,
        "valid_rate": round(good / planned, 4) if supported else None,
        "comparable": comparable if supported else None,
        "planned_probes": len(expected) if supported else None,
        "usable_probes": usable if supported else None,
        "age_days": age,
        "review_days": REVIEW_DAYS,
        "review_due": age is None or age >= REVIEW_DAYS,
    }


def compare_revisions(current: FingerprintProfile, previous: FingerprintProfile) -> dict:
    """The latest displaced version is fixed before looking at any differences."""
    if any(
        getattr(current, k) != getattr(previous, k)
        for k in (
            "profile_id",
            "model_id",
            "depth",
            "family",
            "provider",
            "source",
            "schema_version",
            "probe_pack_version",
        )
    ):
        return {"available": False, "reason": "different_profile"}
    if (
        not recorded_decoding(current.sampling_settings)
        or current.sampling_settings != previous.sampling_settings
    ):
        return {"available": False, "reason": "settings"}
    if not all(profile_health(p)["usable"] for p in (current, previous)):
        return {"available": False, "reason": "quality"}
    # Missing questions on one side still count against paired coverage.
    data = compare_single_token_profiles(current.single_token, previous.single_token)
    prompts, repeats = get_probes_for_depth(current.depth)
    if not data["sufficient_data"] or 5 * data["paired_answers"] < 3 * len(prompts) * repeats:
        return {"available": False, "reason": "overlap"}
    return reference_guard(
        {
            k: data[k]
            for k in (
                "available",
                "paired_answers",
                "num_probes",
                "permutation_p",
                "excess_jsd",
                "n_permutations",
            )
        }
    )
