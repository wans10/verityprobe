"""Offline planning for paired Claude and Gemini tasks. Never send prompts or fit ranges."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass

from verityprobe.probes.reasoning_tasks import Candidate, candidates

# Separate from the fixed Responses panel. End each task type with its own holdout.
TYPES = {"claude": ("queue",), "gemini": ("queue", "ledger")}


def panel(family: str) -> tuple[Candidate, ...]:
    if family not in TYPES:
        raise ValueError("unsupported family")
    tasks = tuple(t for t in candidates("compact-01") if t.name in TYPES[family])
    expected = [(name, index) for name in TYPES[family] for index in range(4)]
    if [(t.name, t.variant) for t in tasks] != expected or len({t.prompt for t in tasks}) != len(
        tasks
    ):
        raise ValueError("invalid panel")
    return tasks


@dataclass(frozen=True)
class Pair:
    """Total output counts from two comparable, complete integer responses."""

    left: int
    right: int

    def __post_init__(self):
        for value in (self.left, self.right):
            if type(value) is not int or not 1 <= value <= 2048:
                raise ValueError("invalid output count")


def screen(samples: Iterable[Pair | None]) -> str | None:
    """Preselect using exactly three valid pairs. Never accept the holdout here."""
    values = list(samples)
    if len(values) != 3:
        raise ValueError("expected three training pairs")
    if any(p is None for p in values):
        return None
    if min(p.left for p in values) + 1 >= 2 * (max(p.right for p in values) + 1):
        return "left"
    if min(p.right for p in values) + 1 >= 2 * (max(p.left for p in values) + 1):
        return "right"
    return None


def evaluate(direction: str | None, holdout: Pair | None) -> str:
    """Missing observations never count as reproducing the separation."""
    if direction is None:
        return "not_selected"
    if direction not in ("left", "right"):
        raise ValueError("unknown direction")
    if holdout is None:
        return "unverified"
    high, low = holdout.left, holdout.right
    if direction == "right":
        high, low = low, high
    if high + 1 >= 2 * (low + 1):
        return "reproduced"
    return "reversed" if high < low else "weaker"


def plan():
    result = {}
    for family, kinds in TYPES.items():
        tasks = panel(family)
        result[family] = {
            "types": kinds,
            "screen_per_model": len(tasks) - len(kinds),
            "holdouts_per_model": len(kinds),
            "max_requests_for_pair": 2 * len(tasks),
        }
    return result


if __name__ == "__main__":
    print(json.dumps({"offline": True, "requests_sent": 0, "plan": plan()}, indent=2))
