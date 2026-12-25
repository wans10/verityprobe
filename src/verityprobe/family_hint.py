"""Optional evidence for an abstention caused solely by a rival's sampling settings."""

from __future__ import annotations

from verityprobe.coded import align
from verityprobe.config import FAMILY_LABELS
from verityprobe.models import FingerprintProfile, IdentificationDecision, IdentificationMatch
from verityprobe.probe_quality import usable_row
from verityprobe.probes.tokenizer import TOKENIZER_PAYLOADS
from verityprobe.routing import recorded_decoding
from verityprobe.stats import (
    _tokenizer_status,
    assess_identification,
    compare_tokenizer_profiles,
    rank_candidate_models,
)


def stable_lead(top: IdentificationMatch, rival: IdentificationMatch) -> bool:
    """The observed short-answer lead must survive removal of every single prompt."""
    a, b = top.jsd_by_probe, rival.jsd_by_probe
    if not a or not b or a.keys() != b.keys() or len(a) < 18:
        return False
    gaps = [round(10000 * b[k]) - round(10000 * a[k]) for k in a]
    return sum(gaps) > max(gaps)


def with_family_hint(
    query: FingerprintProfile,
    refs: list[FingerprintProfile],
    ranks: list[IdentificationMatch],
    decision: IdentificationDecision,
) -> IdentificationDecision:
    """Keep the original level, reason and model ID even when a hint is available."""
    if (
        decision.reason != "incomparable_family"
        or decision.level != "unknown"
        or decision.model_id is not None
        or len(ranks) != len(refs)
        or len(refs) < 2
        or query.depth == "quick"
        or query.protocol_dna.constant_template_suspect
        or query.protocol_dna.mixed_backend_suspect
        or not recorded_decoding(query.sampling_settings)
    ):
        return decision
    lookup = {p.profile_id: p for p in refs}
    if (
        len(lookup) != len(refs)
        or {m.profile_id for m in ranks} != lookup.keys()
        or len({p.model_id.strip().casefold() for p in refs}) != len(refs)
        or any(not r.sufficient_data or r.conflicting_model_id for r in ranks)
    ):
        return decision
    top = ranks[0]
    other = next((r for r in ranks if r.family != top.family), None)
    if (
        not top.compatible
        or top.sampling_mismatch
        or not other
        or not other.sampling_mismatch
        or lookup[top.profile_id].sampling_settings != query.sampling_settings
    ):
        return decision
    for p in (query, *refs):
        if (
            p.provider == "mock"
            or p.source == "demo"
            or not recorded_decoding(p.sampling_settings)
            or p.sampling_settings["api_mode"] == "mock"
            or p.protocol_dna.mixed_backend_suspect
            or p.protocol_dna.constant_template_suspect
            or not p.tokenizer.available
            or not p.tokenizer.deltas.keys() <= TOKENIZER_PAYLOADS.keys()
            or any(type(n) is not int or n <= 0 for n in p.tokenizer.deltas.values())
            or p.probe_pack_version != query.probe_pack_version
            or p.single_token.keys() != query.single_token.keys()
            or not all(usable_row(k, d) for k, d in p.single_token.items())
        ):
            return decision
    for r in ranks:
        ref = align(lookup[r.profile_id], query)
        # Matching every answer histogram, or all but one, may be a replay.
        if sum(ref.single_token[k].counts != d.counts for k, d in query.single_token.items()) < 2:
            return decision
        tok = compare_tokenizer_profiles(query.tokenizer, ref.tokenizer)
        if tok["num_probes"] < 10:
            return decision
        if r.family == top.family:
            if _tokenizer_status(tok) != "pass" or not all(c["match"] for c in tok["comparisons"]):
                return decision
        elif _tokenizer_status(tok) != "fail" or not stable_lead(top, r):
            return decision
    # Check the ordinary family gates without using another provider's metadata
    # as negative evidence. Never use the masked arm to promote a model ID.
    # Mask the reference side only. The actual target must still carry a
    # complete decoding record, including in this sensitivity check.
    masked = [p.model_copy(update={"sampling_settings": {}}) for p in refs]
    _, check = rank_candidate_models(query, masked)
    if [(r.profile_id, r.composite_similarity) for r in check] != [
        (r.profile_id, r.composite_similarity) for r in ranks
    ] or assess_identification(check).family != top.family:
        return decision
    label = FAMILY_LABELS[top.family]
    return decision.model_copy(
        update={
            "family_hint": top.family,
            "summary_zh": decision.summary_zh
            + f" 辅助家族提示为 {label['zh']}。分词计数和逐题复核支持这一方向，正式归因仍为未知。",
            "summary_en": decision.summary_en
            + f" Token counts and prompt checks suggest {label['en']}. Formal attribution remains unknown.",
        }
    )
