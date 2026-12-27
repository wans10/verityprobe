"""Describe differences between the two signed references, without scoring a query."""

from __future__ import annotations

from verityprobe.coded import CodedRow
from verityprobe.models import FingerprintProfile
from verityprobe.probe_quality import consistent_row
from verityprobe.sibling import STANDARD


def reference_overlap(a: FingerprintProfile, b: FingerprintProfile) -> dict | None:
    """Minimum histogram changes for the least and most distinct half of the questions.

    With equal sample sizes, each substitution can reduce L1 distance by at most two.
    Keeping the overlap and reassigning the surplus attains that bound. Costs add
    across prompts because answers to different prompts are not interchangeable.
    """
    if (
        a.family != b.family
        or a.provider != b.provider
        or a.profile_id == b.profile_id
        or a.model_id == b.model_id
        or not a.sampling_settings
        or a.sampling_settings != b.sampling_settings
    ):
        return None
    differences = []
    for profile in (a, b):
        if (
            profile.single_token.keys() != STANDARD
            or profile.depth != "standard"
            or profile.source != "official"
        ):
            return None
        for pid, row in profile.single_token.items():
            if (
                not isinstance(row, CodedRow)
                or row._release_version != 2
                or not consistent_row(pid, row)
                or row.error_count
                or row.total_trials != 10
                or sum(row.counts.values()) != 10
            ):
                return None
    for pid in STANDARD:
        left, right = a.single_token[pid].counts, b.single_token[pid].counts
        shared = sum(min(v, right.get(w, 0)) for w, v in left.items())
        differences.append(10 - shared)
    differences.sort()
    half = len(differences) // 2
    if not half or len(differences) % 2:
        return None
    return {
        "questions": len(differences),
        "identical": differences.count(0),
        "half_questions": half,
        "half_answers": 10 * half,
        "min_changes": sum(differences[:half]),
        "max_changes": sum(differences[-half:]),
    }


def describe_overlap(data: dict, *, english: bool = False) -> str:
    same, count, half, n, low, high = (
        data[k]
        for k in (
            "identical",
            "questions",
            "half_questions",
            "half_answers",
            "min_changes",
            "max_changes",
        )
    )
    if english:
        return (
            f"The two references have identical counts on {same} of {count} prompts. "
            f"Across {half} prompts, matching the other reference requires changing at least "
            f"{low} of {n} answers for the most similar set and {high} for the most distinct set. "
            "Routing changes on similar prompts can go unnoticed. These figures describe the references only."
        )
    return (
        f"两份基准有 {same}/{count} 道题的短答分布完全相同。"
        f"选取最相似的 {half} 道题，{n} 条短答中只需改动 {low} 条即可匹配另一份基准的分布。"
        f"换成差异最大的 {half} 道题，至少需改动 {high} 条。"
        "分流若集中在相似题上，可能漏检。以上只比较基准，无法估计本次分流比例。"
    )
