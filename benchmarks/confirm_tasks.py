"""Offline validation on fresh examples. No endpoints, credentials, enrollment or ID inference."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

from verityprobe.probes.reasoning_tasks import EXPLICIT, SUFFIX, Candidate, candidates

ARMS = {"claude": ("original", "explicit"), "gemini": ("ledger_a", "ledger_b")}


def _fresh(kind: str, seed: str) -> tuple[Candidate, ...]:
    return tuple(item for item in candidates(seed) if item.name == kind)


def panel(family: str) -> tuple[Candidate, ...]:
    if family == "claude":
        original = _fresh("queue", "confirm-queue-01")
        left = [replace(t, name="original") for t in original]
        right = [
            replace(t, name="explicit", prompt=t.prompt.removesuffix(SUFFIX) + EXPLICIT)
            for t in original
        ]
        # Balance order within each question and separate the two presentations.
        tasks = [left[0], right[1], right[2], left[3], right[0], left[1], left[2], right[3]]
    elif family == "gemini":
        tasks = [
            replace(t, name=name)
            for name, seed in zip(
                ARMS[family], ("confirm-ledger-02", "confirm-ledger-03"), strict=True
            )
            for t in _fresh("ledger", seed)
        ]
    else:
        raise ValueError("unsupported family")
    if len({t.prompt for t in tasks}) != 8 or len({t.answer for t in tasks}) != (
        4 if family == "claude" else 8
    ):
        raise ValueError("unexpected panel")
    return tuple(tasks)


@dataclass(frozen=True)
class Observation:
    """Counts and the local score of a complete, matched response."""

    inputs: int
    output: int
    correct: bool

    def __post_init__(self):
        if (
            type(self.inputs) is not int
            or not 1 <= self.inputs <= 1_000_000
            or type(self.output) is not int
            or not 1 <= self.output <= 2048
            or type(self.correct) is not bool
        ):
            raise ValueError("invalid observation")


def compare_four(
    pairs: dict[int, tuple[Observation | None, Observation | None]],
) -> dict:
    """Keep the original direction fixed. The left model previously used more output."""
    if len(pairs) != 4 or any(type(k) is not int or k not in range(4) for k in pairs):
        raise ValueError("expected four different indexed pairs")
    eligible = []
    for left, right in pairs.values():
        if left is None or right is None:
            continue
        if not isinstance(left, Observation) or not isinstance(right, Observation):
            raise ValueError("unexpected observation")
        if left.inputs == right.inputs:
            eligible.append((left, right))
    left_only = sum(a.correct and not b.correct for a, b in eligible)
    right_only = sum(b.correct and not a.correct for a, b in eligible)
    usage = "incomplete"
    if len(eligible) == 4:
        if min(a.output for a, _ in eligible) + 1 >= 2 * (max(b.output for _, b in eligible) + 1):
            usage = "reproduced"
        elif min(b.output for _, b in eligible) + 1 >= 2 * (max(a.output for a, _ in eligible) + 1):
            usage = "reversed"
        else:
            usage = "overlap"
    # Counts and accuracy share the same answers. Never count them as independent votes.
    if usage != "reproduced":
        check = "withhold"
    elif left_only and right_only:
        check = "mixed_outcomes"
    elif right_only:
        check = "shorter_more_correct"
    elif left_only >= 2:
        check = "longer_more_correct"
    else:
        check = "usage_only"
    return {
        "eligible": len(eligible),
        "usage": usage,
        "left_only_correct": left_only,
        "right_only_correct": right_only,
        "cross_check": check,
    }


def format_changes(before: dict[int, str], after: dict[int, str]) -> dict:
    """Count both gains and losses on the same question, with truncations separate."""
    for sample in (before, after):
        if (
            len(sample) != 4
            or any(type(k) is not int or k not in range(4) for k in sample)
            or any(v not in ("C", "W", "I", "T") for v in sample.values())
        ):
            raise ValueError("invalid format comparison")
    a, b = ({i for i, v in arm.items() if v in ("C", "W")} for arm in (before, after))
    return {
        "valid_before": len(a),
        "valid_after": len(b),
        "gained": len(b - a),
        "lost": len(a - b),
        "truncated_before": list(before.values()).count("T"),
        "truncated_after": list(after.values()).count("T"),
    }


if __name__ == "__main__":
    print(json.dumps({family: len(panel(family)) for family in ARMS}))
