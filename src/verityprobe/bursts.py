"""Scan within a paired batch for short runs of unusual answers.

The order is the scheduled probe order (round, then prompt), not response
arrival time. Keep missing slots in place. Only aggregate results leave here.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

Rounds = dict[str, list[str]]
PERMUTATIONS = 4999
SEED = 877
ALPHA = 0.0002


def _windows(prompts: int, rounds: int, *, spaced: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Use the same intervals for the observation and for every permutation."""
    if spaced:
        # No interval may jump over the pause. Calibrate a single maximum
        # across both batches, keeping the schedule of each batch intact.
        cut = rounds // 2
        first = _windows(prompts, cut)
        second = _windows(prompts, rounds - cut)
        return (
            np.concatenate((first[0], second[0] + cut * prompts)),
            np.concatenate((first[1], second[1] + cut * prompts)),
        )
    starts, ends = [], []
    for width in (prompts // 2, prompts, 2 * prompts):
        last = prompts * rounds - width
        for start in range(0, last, max(1, prompts // 5)):
            starts.append(start)
            ends.append(start + width)
        starts.append(last)
        ends.append(last + width)
    return np.array(starts), np.array(ends)


def _scan(
    series: Rounds,
    pooled: dict[str, Counter[str]],
    starts: np.ndarray,
    ends: np.ndarray,
    *,
    spaced: bool = False,
) -> dict[str, Any]:
    """Test time exchangeability separately within each prompt on this side.

    Inverse pooled counts are invariant to the permutations. Centering within
    each prompt removes differences in its natural answer diversity. The max
    over all widths and positions is recomputed for every draw.
    """
    rng = np.random.default_rng(SEED)
    m, n = len(series), len(next(iter(series.values())))
    columns = []
    for column, (key, values) in enumerate(series.items()):
        if key not in pooled:
            continue
        # A change between batches is handled by the existing drift test.
        # Shuffle only within one batch so it cannot look like a local burst.
        spans = ((0, n // 2), (n // 2, n)) if spaced else ((0, n),)
        for lo, hi in spans:
            valid = [i for i in range(lo, hi) if values[i]]
            if not valid:
                continue
            scores = np.array([1.0 / pooled[key][values[i]] for i in valid])
            scores -= scores.mean()
            columns.append((column, valid, scores))

    # Count the observed arrangement as one draw. Chunk the fixed-size
    # distribution so a deep scan never needs a full permutations x slots array.
    scale = np.sqrt(ends - starts)
    exceedances = 0
    for offset in range(0, PERMUTATIONS + 1, 1000):
        size = min(1000, PERMUTATIONS + 1 - offset)
        first = int(offset == 0)
        samples = np.zeros((size, n, m))
        for column, valid, scores in columns:
            if first:
                samples[0, valid, column] = scores
            samples[first:, valid, column] = rng.permuted(
                np.broadcast_to(scores, (size - first, len(valid))), axis=1
            )
        flat = samples.reshape(size, -1)
        cumulative = np.zeros((size, n * m + 1))
        np.cumsum(flat, axis=1, out=cumulative[:, 1:])
        windows = (cumulative[:, ends] - cumulative[:, starts]) / scale
        peaks = windows.max(axis=1)
        if first:
            observed = peaks[0]
            index = int(windows[0].argmax())
            start, end = int(starts[index]), int(ends[index])
            support = len({i % m for i in range(start, end) if flat[0, i] > 1e-10})
        exceedances += int(np.count_nonzero(peaks >= observed - 1e-10))
    p = exceedances / (PERMUTATIONS + 1)
    suspect = p <= ALPHA and support >= 4
    result = {"permutation_p": p, "suspect": suspect}
    if suspect:
        # Human-readable inclusive slots, never a substitution count or a time.
        result.update(first_slot=start + 1, last_slot=end, supporting_probes=support)
    return result


def burst_test(target: Rounds, reference: Rounds, *, spaced: bool = False) -> dict[str, Any]:
    """Compare aligned schedules. Neither endpoint contributes to the other's order."""
    if not target or target is reference or list(target) != list(reference):
        return {"available": False}
    lengths = {len(v) for side in (target, reference) for v in side.values()}
    if len(lengths) != 1 or (n := lengths.pop()) < 10:
        return {"available": False}
    pooled = {}
    for key in target:
        t, r = (Counter(filter(None, side[key])) for side in (target, reference))
        if min(t.total(), r.total()) >= math.ceil(0.8 * n):
            pooled[key] = t + r
    if len(pooled) < max(10, 0.8 * len(target)):
        return {"available": False}

    starts, ends = _windows(len(target), n, spaced=spaced)
    return {
        "available": True,
        "num_probes": len(pooled),
        "total_slots": n * len(target),
        "windows": len(starts),
        "threshold": ALPHA,
        "n_permutations": PERMUTATIONS,
        "seed": SEED,
        "target": _scan(target, pooled, starts, ends, spaced=spaced),
        "reference": _scan(reference, pooled, starts, ends, spaced=spaced),
    }
