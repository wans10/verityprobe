"""Check a local shift after a signed short-answer pair has a supported candidate."""

from __future__ import annotations

from math import comb

from verityprobe.probe_quality import consistent_row
from verityprobe.routing import Answers
from verityprobe.sibling import STANDARD

DRAWS = 10
# Account for every prompt and either choice of leader. This is a review
# trigger conditional on the two reference panels, never an identity score.
COMPARISONS = 2 * len(STANDARD)


def upper_count(observed: int, pooled: int) -> int:
    """Number of allocations with at least this many peer-vocabulary hits."""
    return sum(
        comb(pooled, k) * comb(2 * DRAWS - pooled, DRAWS - k)
        for k in range(observed, min(DRAWS, pooled) + 1)
    )


def shifted_prompts(query: Answers, candidate: Answers, peer: Answers) -> list[str] | None:
    """Test the peer's fixed vocabulary without inspecting or reporting answer text.

    The peer alone defines the set. Under exchangeability of query and candidate
    draws for a prompt, condition on their pooled number of hits. No assumption
    of independence between prompts is required for the multiplicity correction.
    """
    panels = query, candidate, peer
    if any(row.keys() != STANDARD for row in panels) or any(
        not consistent_row(pid, sample)
        or sample.error_count
        or sample.total_trials != DRAWS
        or sum(sample.counts.values()) != DRAWS
        for panel in panels
        for pid, sample in panel.items()
    ):
        return None
    flagged = []
    denominator = comb(2 * DRAWS, DRAWS)
    for pid in sorted(STANDARD):
        vocabulary = peer[pid].counts
        hits, baseline = (
            sum(panel[pid].counts.get(token, 0) for token in vocabulary)
            for panel in (query, candidate)
        )
        if hits > baseline and 20 * COMPARISONS * upper_count(hits, hits + baseline) <= denominator:
            flagged.append(pid)
    return flagged
