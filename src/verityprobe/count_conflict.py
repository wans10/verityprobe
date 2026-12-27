"""Explain a signed cross-family count conflict without changing any decision."""

from __future__ import annotations

from verityprobe.coded import CodedRow, coded
from verityprobe.config import FAMILY_LABELS
from verityprobe.models import FingerprintProfile, VerificationReport
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.stats import _tokenizer_status, compare_tokenizer_profiles

MIN_COMMON = 10


def _usable(p: FingerprintProfile) -> bool:
    counts = p.tokenizer.deltas
    return (
        p.tokenizer.available
        and p.provider != "mock"
        and p.source != "demo"
        and not p.protocol_dna.mixed_backend_suspect
        and not p.protocol_dna.constant_template_suspect
        and counts.keys() <= TOKENIZER_PAYLOADS.keys()
        and len(set(counts.values())) >= 3
        and all(type(v) is int and 0 < v <= 10_000_000 for v in counts.values())
    )


def count_conflict(
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> dict | None:
    """Use the same payloads for every family. Never break ties by reference order."""
    if coded(query) or not _usable(query) or not coded(claim):
        return None
    refs = [p for p in candidates if coded(p)]
    if (
        not any(p is claim for p in refs)
        or len({p.model_id.strip().casefold() for p in refs}) != len(refs)
        or any(
            p.source != "official"
            or p.family == "unknown"
            or p.family not in FAMILY_LABELS
            or p.depth != "standard"
            or p.probe_pack_version != query.probe_pack_version
            or p.schema_version != query.schema_version
            or not _usable(p)
            for p in refs
        )
    ):
        return None
    versions = {
        row._release_version if isinstance(row, CodedRow) else None
        for p in refs
        for row in p.single_token.values()
    }
    if len(versions) != 1 or None in versions:
        return None
    counts = query.tokenizer.deltas
    keys = set(counts)
    for p in refs:
        keys.intersection_update(p.tokenizer.deltas)
    # A missing observation in one family must never conceal a mismatch on another.
    if len(keys) < MIN_COMMON or len(keys) != len(counts):
        return None

    matches = []
    for p in refs:
        if all(counts[k] == p.tokenizer.deltas[k] for k in keys):
            matches.append(p)
        elif _tokenizer_status(compare_tokenizer_profiles(query.tokenizer, p.tokenizer)) != "fail":
            return None
    if len(matches) < 2 or len({p.family for p in matches}) != 1:
        return None
    family = matches[0].family
    if family == claim.family:
        return None

    gaps = [counts[k] - claim.tokenizer.deltas[k] for k in keys]
    # Require several differences that a fixed framing shift and ±1 jitter cannot explain.
    if max(sum(start <= gap <= start + 2 for gap in gaps) for start in gaps) > len(gaps) - 3:
        return None
    return {
        "matched_family": family,
        "common": len(keys),
        "claim_exact": gaps.count(0),
        "matching_references": len(matches),
        "library_version": next(iter(versions)),
    }


def attach_count_conflict(
    report: VerificationReport,
    query: FingerprintProfile,
    claim: FingerprintProfile,
    candidates: list[FingerprintProfile],
) -> None:
    """A count-only retest clue. Do not assign an identity or alter similarity."""
    if report.mode != "registry" or report.verdict == "VERIFIED_GENUINE":
        return
    short = next((s for s in report.layers if s.name == "single_token"), None)
    if (
        not short
        or not short.details.get("sufficient_data")
        or short.details.get("within_scan", {}).get("suspect")
    ):
        return
    info = count_conflict(query, claim, candidates)
    if not info:
        return
    report.reference_info["count_conflict"] = info
    family = FAMILY_LABELS[info["matched_family"]]
    n, same = info["common"], info["claim_exact"]
    report.summary_zh += (
        f" 分词计数冲突。{n} 项输入增量中仅 {same} 项与声明基准相符，"
        f"全部符合库中 {family['zh']} 的计数模式。网关可能重算用量，"
        "请核对计量方式并用相同参数复测。仅凭计数无法确认实际型号。"
    )
    report.summary_en += (
        f" Token count conflict. Only {same} of {n} input deltas match the claim, "
        f"while all match a {family['en']} count pattern in the library. "
        "Gateways may recalculate usage. Check metering and retest with matched settings. "
        "Counts alone cannot identify the model."
    )
