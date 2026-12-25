"""Eligibility for a clean comparison, separate from short-answer coverage."""

from __future__ import annotations

from verityprobe.models import FingerprintProfile, StylometryProfile
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES
from verityprobe.probes.hard_probes import get_hard_probes_for_depth

MIN_BEHAVIOR = 3
MIN_HARD = 2
BEHAVIOR_IDS = frozenset(p.probe_id for p in BEHAVIORAL_PROBES)
COMPLETED = frozenset({"pass", "fail", "unknown"})


def completed_behavior(style: StylometryProfile) -> set[str]:
    """A complete, incorrect reply is still evidence. Never use a truncated excerpt."""
    if style.sample_outputs:
        return {
            k
            for k, text in style.sample_outputs.items()
            if text.strip() and (k not in style.checks or style.checks[k] in COMPLETED)
        }
    return {k for k, status in style.checks.items() if status in COMPLETED}


def task_coverage(profile: FingerprintProfile) -> dict:
    """Use explicit task inventories for new public releases. Mark legacy unknowns separately."""
    style, hard = profile.stylometry, profile.hard_probes
    expected = {q.probe_id for q in get_hard_probes_for_depth(profile.depth)}
    n_behavior = len(completed_behavior(style) & BEHAVIOR_IDS)
    n_hard = len((hard.results.keys() - hard.excluded.keys()) & expected)
    complete = (
        style.checks.keys() == BEHAVIOR_IDS
        and not (hard.results.keys() & hard.excluded.keys())
        and hard.results.keys() | hard.excluded.keys() == expected
    )
    shortfall = (
        bool(style.checks)
        and n_behavior < MIN_BEHAVIOR
        or bool(hard.excluded)
        and n_hard < MIN_HARD
    )
    ready = bool(
        complete
        and n_behavior >= MIN_BEHAVIOR
        and n_hard >= MIN_HARD
        and style.features
        and hard.available
    )
    return {
        "behavior_completed": n_behavior,
        "behavior_required": MIN_BEHAVIOR,
        "behavior_total": len(BEHAVIOR_IDS),
        "behavior_truncated": sum(v == "truncated" for v in style.checks.values()),
        "hard_completed": n_hard,
        "hard_required": MIN_HARD,
        "hard_total": len(expected),
        "inventory_complete": complete,
        "sufficient": ready,
        "limited": shortfall or (complete and not ready),
    }
