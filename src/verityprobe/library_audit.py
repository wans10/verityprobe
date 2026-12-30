"""Read-only checks for mistaken attributions when a reference is missing."""

from __future__ import annotations

from collections import Counter, defaultdict
from urllib.parse import unquote

from verityprobe.coded import align, coded
from verityprobe.config import redact_secret_values
from verityprobe.models import PROBE_PACK_VERSION, FingerprintProfile, IdentificationMatch
from verityprobe.routing import recorded_decoding
from verityprobe.stats import (
    MIN_ID_PAIRS,
    assess_identification,
    rank_candidate_models,
    select_references,
)


def _label(p: FingerprintProfile) -> str:
    return p.model_id.strip().casefold()


def _eligible(
    profiles: list[FingerprintProfile], pack: str
) -> tuple[list[FingerprintProfile], int]:
    selected = select_references(profiles, probe_pack_version=pack, simulated=False)
    families = defaultdict(set)
    for p in selected:
        if p.family != "unknown":
            families[_label(p)].add(p.family)
    conflicts = {k for k, v in families.items() if len(v) > 1}
    entries = [p for p in selected if p.family != "unknown" and _label(p) not in conflicts]
    return sorted(entries, key=lambda p: (p.family, _label(p))), len(conflicts)


def _display(model_id: str | None) -> str | None:
    if model_id is None:
        return None
    decoded = unquote(model_id)
    if "://" in decoded or not decoded.isprintable() or redact_secret_values(model_id) != model_id:
        return "[REDACTED]"
    return model_id


def _outcome(family: str, ranking: list[IdentificationMatch]) -> dict:
    decision = assess_identification(ranking)
    if decision.family not in ("unknown", family):
        status = "wrong_family"
    elif decision.model_id is not None:
        status = "wrong_id"
    elif decision.family == family:
        status = "family_only"
    elif decision.reason in {
        "incomparable_family",
        "sampling_mismatch",
        "invalid_evidence",
        "conflicting_model_id",
        "insufficient_data",
        "single_family",
    }:
        status = "insufficient"
    else:
        status = "abstained"
    # A family conclusion can be usable even when no version can be checked.
    # Count only decisions that actually compared siblings with enough pairs.
    return {
        "status": status,
        "reason": decision.reason,
        "called_family": decision.family,
        "called_id": _display(decision.model_id),
        "id_compared": decision.model_margin is not None
        and ranking[0].paired_answers >= MIN_ID_PAIRS,
    }


def _summarize(rows: list[dict], key: str) -> dict:
    results = [row[key] for row in rows]
    counts = Counter(r["status"] for r in results)
    return {
        "tested": len(results) - counts["insufficient"],
        "insufficient": counts["insufficient"],
        "id_compared": sum(r["id_compared"] for r in results),
        "wrong_ids": sum(r["called_id"] is not None for r in results),
        "wrong_families": counts["wrong_family"],
        "family_only": counts["family_only"],
        "abstained": counts["abstained"],
    }


def audit_library(profiles: list[FingerprintProfile], *, pack: str = PROBE_PACK_VERSION) -> dict:
    """Use reference_profiles() for local data. Benchmarks supply a separate panel."""
    bank, conflicts = _eligible(profiles, pack)
    # Signed profiles can also be the held-out query. Use the same symbols on
    # both sides, without persisting joined rows or exposing any answers.
    observed = [p for p in bank if not coded(p)]
    if observed:
        bank = [align(p, *observed) if coded(p) else p for p in bank]
    rows = []
    for p in bank:
        # One entry per normalized ID, no conflicts. Pair scores are independent
        # of the rest of the bank. The decision ignores relative softmax weights
        # and insufficient matches, so the family check can reuse this ranking.
        others = [r for r in bank if _label(r) != _label(p)]
        ranking = []
        if len({r.family for r in others}) >= 2:
            blind = p.model_copy(
                update={
                    "profile_id": "held-out",
                    "model_id": "unknown",
                    "display_name": "unknown",
                    "family": "unknown",
                    "content_sha256": "",
                    "notes": "",
                }
            )
            _, ranking = rank_candidate_models(blind, others)
        rows.append(
            {
                "family": p.family,
                "model_id": _display(p.model_id),
                "depth": p.depth,
                "without_id": _outcome(p.family, ranking),
                "without_family": _outcome(p.family, [m for m in ranking if m.family != p.family]),
            }
        )
    return {
        "models": len(bank),
        "families": len({p.family for p in bank}),
        "excluded_conflicts": conflicts,
        "unknown_settings": sum(not recorded_decoding(p.sampling_settings) for p in bank),
        "without_id": _summarize(rows, "without_id"),
        "without_family": _summarize(rows, "without_family"),
        "rows": rows,
    }
