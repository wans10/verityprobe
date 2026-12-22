"""Coordinate two short-answer windows without scheduling extra probes."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Callable

from verityprobe.bursts import Rounds
from verityprobe.models import SingleTokenDistribution
from verityprobe.stats import compare_single_token_profiles

MAX_SPLIT_DELAY = 3600
SPACED_REFERENCE_ALPHA = 0.005


def reference_guard(drift: dict) -> dict:
    """Withhold conclusions on a shifting control. Never trigger a relay alert."""
    if not drift.get("available"):
        return drift
    return {
        **drift,
        "threshold": SPACED_REFERENCE_ALPHA,
        "suspect": drift["permutation_p"] <= SPACED_REFERENCE_ALPHA and drift["excess_jsd"] >= 0.06,
    }


class SplitSchedule:
    """One shared barrier per live comparison. The second side cannot race ahead."""

    def __init__(self, delay: int, notify: Callable[[int], None]):
        self.delay = delay
        self.notify = notify
        self.barrier = asyncio.Barrier(2)
        self.elapsed = 0.0

    async def checkpoint(self, index: int, repeats: int) -> None:
        if index == 0:
            await self.barrier.wait()
        elif index == repeats // 2:
            if await self.barrier.wait() == 0:
                self.notify(self.delay)
                start = time.monotonic()
                await asyncio.sleep(self.delay)
                self.elapsed = time.monotonic() - start
            await self.barrier.wait()


def window_quality(target: Rounds, reference: Rounds) -> list[dict]:
    """Apply the usual data requirements to each window, without testing twice."""
    lengths = {len(row) for side in (target, reference) for row in side.values()}
    if not target or target.keys() != reference.keys() or len(lengths) != 1:
        return []
    n = lengths.pop()
    if n < 10:
        return []

    def rows(side, start, end):
        result = {}
        for key, values in side.items():
            counts = Counter(filter(None, values[start:end]))
            result[key] = SingleTokenDistribution(
                probe_id=key,
                counts=dict(counts),
                total_trials=end - start,
                error_count=end - start - counts.total(),
            )
        return result

    result = []
    for start, end in ((0, n // 2), (n // 2, n)):
        # One draw is sufficient here, as for the adaptive batch quality gate.
        # Never surface this p-value or use it in the verdict.
        data = compare_single_token_profiles(
            rows(target, start, end),
            rows(reference, start, end),
            n_permutations=1,
        )
        result.append(
            {
                "attempts_per_side": len(target) * (end - start),
                **{
                    k: data[k]
                    for k in (
                        "paired_answers",
                        "target_valid_rate",
                        "ref_valid_rate",
                        "coverage",
                        "sufficient_data",
                    )
                },
            }
        )
    return result
