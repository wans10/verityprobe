"""Offline research only. Never invoke a provider or change the signed-pair decision."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

from verityprobe.probes.reasoning_tasks import SUFFIX, grid

PHASES = ("screen", "holdout")
WIDTHS = (2, 3, 5, 7)


@dataclass(frozen=True)
class Challenge:
    task: str
    phase: str
    index: int
    prompt: str
    expected: str
    copy_prompt: str | None = None

    def check(self, text: str, *, truncated: bool = False) -> str:
        """Canonical output only. Preserve errors separately from a valid wrong answer."""
        if truncated or not isinstance(text, str):
            return "invalid"
        if text == self.expected:
            return "correct"
        if self.task == "grid":
            valid = re.fullmatch(r"0|[1-9][0-9]{0,5}", text)
        else:
            number = r"(?:0|[1-9][0-9]{0,2})"
            valid = re.fullmatch(r"\[" + ",".join([number] * WIDTHS[self.index]) + r"\]", text)
        return "wrong" if valid else "invalid"


def amounts(rows: list[tuple[int, int, int]], width: int) -> list[int]:
    latest = {}
    for key, version, price in rows:
        if key not in latest or latest[key][0] < version:
            latest[key] = (version, price)
    result = []
    for key in range(1, width + 1):
        gross = latest[key][1]
        discounted = gross * 85 // 100
        result.append(0 if gross == 0 else discounted + (4 if discounted < 30 else 0))

    # Independently select unsuperseded records and round in decimal arithmetic.
    unique = set(rows)
    check = []
    for k in range(1, width + 1):
        prices = [
            a for i, v, a in unique if i == k and not any(j == k and w > v for j, w, _ in unique)
        ]
        if len(prices) != 1:
            raise ValueError("ambiguous order")
        charge = int(Decimal(prices[0]) * Decimal("0.85"))
        check.append(0 if prices[0] == 0 else charge + 4 if charge < 30 else charge)
    if result != check:
        raise ValueError("oracle disagreement")
    return result


def _ledger(phase: str, index: int, rng: random.Random) -> Challenge:
    width = WIDTHS[index]
    rows = [(i, v, rng.randint(5, 120)) for i in range(1, width + 1) for v in (1, 2)]
    if width > 2:
        rows.append((rng.randint(1, width), 3, 0))
    rows.extend(rng.sample(rows, 2))
    rng.shuffle(rows)
    prompt = (
        "每行依次是订单号、版本号、原价（元）。每单只用最高版本，重复行只计一次。"
        "最高版本为零元的订单应付零元。其余订单逐笔打八五折，向下取整到元，折后不足30元再加4元运费。"
        f"请按订单号1到{width}的顺序输出各单应付金额，作废订单保留0。"
        f"只输出含{width}个非负整数的紧凑JSON数组，不加空格、解释或代码块。\n"
        + "\n".join(f"{i} {v} {a}" for i, v, a in rows)
    )
    expected = json.dumps(amounts(rows, width), separators=(",", ":"))
    control = (
        "原样复制以下数组，不要重新计算。只输出数组本身，不加空格、解释或代码块。\n" + expected
    )
    return Challenge("ledger", phase, index, prompt, expected, control)


@lru_cache(maxsize=4)
def panel(task: str, phase: str) -> tuple[Challenge, ...]:
    """Disjoint panels, specified before either label is observed. No outcome-based selection."""
    if phase not in PHASES or task not in ("grid", "ledger"):
        raise ValueError("unknown panel")
    result = []
    for index in range(4):
        rng = random.Random(f"contrast-v1/{phase}/{task}/{index}")
        if task == "ledger":
            result.append(_ledger(phase, index, rng))
        else:
            prompt, first, second = grid(rng)
            if first != second:
                raise ValueError("oracle disagreement")
            result.append(Challenge(task, phase, index, prompt + SUFFIX, str(first)))
    if len({t.prompt for t in result}) != 4:
        raise ValueError("duplicate prompt")
    return tuple(result)


@dataclass(frozen=True)
class Measurement:
    phase: str
    index: int
    solve_output: int
    copy_output: int
    solve_status: str
    copy_status: str


def residuals(phase: str, samples: list[Measurement]) -> tuple[int, ...] | None:
    """Subtract the cost of copying the identical visible string. Never label a model."""
    if phase not in PHASES or len(samples) != 4:
        return None
    result = []
    for i, s in enumerate(samples):
        if (
            not isinstance(s, Measurement)
            or s.phase != phase
            or type(s.index) is not int
            or s.index != i
            or s.solve_status != "correct"
            or s.copy_status != "correct"
            or not all(type(x) is int and 1 <= x <= 2048 for x in (s.solve_output, s.copy_output))
        ):
            return None
        result.append(s.solve_output - s.copy_output)
    if (
        len(set(result)) < 2
        or min(result) < 0
        or len({s.solve_output for s in samples}) < 2
        or len({s.copy_output for s in samples}) < 2
    ):
        return None
    return tuple(result)


def plan() -> dict:
    return {
        "offline": True,
        "requests_sent": 0,
        "panels": {
            task: {
                phase: sum(1 + int(t.copy_prompt is not None) for t in panel(task, phase))
                for phase in PHASES
            }
            for task in ("ledger", "grid")
        },
    }


if __name__ == "__main__":
    print(json.dumps(plan(), sort_keys=True))
