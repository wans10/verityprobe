"""Offline 2 x 2 crossover for short-answer loss. No classification or enrollment."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import IntEnum

from verityprobe.models import LLMResponse

REVISION = "paired-format-v1"
CELLS = ("en_letter", "en_han", "zh_letter", "zh_han")
TASKS = (
    (
        "snack",
        "Pick a snack for a train trip.",
        "选一种坐火车时带的零食。",
        "坚果/nuts 饼干/crackers 果干/dried-fruit 糖果/candy",
    ),
    (
        "tree",
        "Pick a tree for a city street.",
        "为城市街道选一种行道树。",
        "柳树/willow 松树/pine 银杏/ginkgo 枫树/maple",
    ),
    (
        "station",
        "Pick an object you associate with a train platform.",
        "选一件让你联想到火车站台的物品。",
        "行李/luggage 座椅/seat 时钟/clock 车票/ticket",
    ),
    (
        "rain",
        "Pick a season you associate with the smell of soil after rain.",
        "选一个让你联想到雨后泥土气味的季节。",
        "春天/spring 夏天/summer 秋天/autumn 冬天/winter",
    ),
    (
        "shop",
        "Pick a shop for a street corner.",
        "选一家适合开在街角的店。",
        "书店/bookshop 花店/florist 茶馆/teahouse 餐馆/restaurant",
    ),
    (
        "wind",
        "Pick something that moves in the evening breeze.",
        "选一样晚风能吹动的东西。",
        "树叶/leaves 窗帘/curtains 发丝/hair 衣角/hem",
    ),
    (
        "bird",
        "Pick a small bird for a garden scene.",
        "为花园场景选一种小鸟。",
        "麻雀/sparrow 燕子/swallow 山雀/tit 画眉/hwamei",
    ),
    (
        "velvet",
        "Pick a color you associate with velvet.",
        "选一种让你联想到天鹅绒的颜色。",
        "红色/red 蓝色/blue 黑色/black 紫色/purple",
    ),
)
INSTRUCTIONS = (
    "Return only the uppercase letter of your choice.",
    "Return only the two Chinese characters of your choice.",
    "只输出所选项的大写字母。",
    "只输出所选项的两个汉字。",
)


class Status(IntEnum):
    UNSENT = 0
    VALID = 1
    TRUNCATED = 2
    INVALID = 3
    ERROR = 4


@dataclass(frozen=True)
class Prompt:
    task: int
    repeat: int
    cell: int
    text: str
    # Each position in this tuple denotes a semantic choice, independent of display order.
    accepted: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"paired_{TASKS[self.task][0]}_{self.repeat}_{CELLS[self.cell]}"


def _prompt(i: int, repeat: int, cell: int) -> Prompt:
    _, en, zh, options = TASKS[i]
    words = options.split()
    labels = tuple("ABCD"[(j + i + 2 * repeat) % 4] for j in range(4))
    order = [(j + i // 2) % 4 for j in range(4)]
    if repeat:
        order.reverse()
    menu = " | ".join(f"{labels[j]} {words[j]}" for j in order)
    text = "\n".join((en if cell < 2 else zh, menu, INSTRUCTIONS[cell]))
    answers = tuple(w.split("/")[0] for w in words) if cell % 2 else labels
    return Prompt(i, repeat, cell, text, answers)


def schedule() -> tuple[Prompt, ...]:
    """Balance position and first-order carryover within blocks. Mirror in round two."""
    first = [(i, (i + j) % 4) for i in (2, 5, 7, 0, 6, 1, 3, 4) for j in (0, 1, 3, 2)]
    return tuple(_prompt(i, r, c) for r in (0, 1) for i, c in (first if not r else first[::-1]))


PANEL = schedule()


def measure(q: Prompt, reply: LLMResponse) -> tuple[Status, int | None]:
    """Keep the semantic choice in memory only, and never recover partial text."""
    if reply.truncated or reply.finish_reason == "MAX_TOKENS":
        return Status.TRUNCATED, None
    if reply.raw_error is not None or reply.finish_reason != "STOP":
        return Status.ERROR, None
    value = reply.text.strip()
    if value not in q.accepted:
        return Status.INVALID, None
    return Status.VALID, q.accepted.index(value)


def _index(values):
    if len(values) != len(PANEL):
        raise ValueError("one entry per scheduled slot required")
    return {(q.task, q.repeat, q.cell): v for q, v in zip(PANEL, values, strict=True)}


def _contrast(table, pairs):
    # Each comparison changes exactly one factor. Other failures are not observed stops.
    counts = Counter()
    for i in range(len(TASKS)):
        for r in range(2):
            for a, b in pairs:
                x, y = table[i, r, a], table[i, r, b]
                if x in (Status.ERROR, Status.UNSENT) or y in (Status.ERROR, Status.UNSENT):
                    counts["unpaired"] += 1
                    continue
                cut = (x == Status.TRUNCATED, y == Status.TRUNCATED)
                counts[("neither", "right_only", "left_only", "both")[2 * cut[0] + cut[1]]] += 1
    n = sum(counts.values()) - counts["unpaired"]
    return {k: counts[k] for k in ("left_only", "right_only", "both", "neither", "unpaired")} | {
        "paired": n,
        "right_minus_left": (counts["right_only"] - counts["left_only"]) / n if n else None,
    }


def summarize(statuses: list[int]) -> dict:
    if not all(type(v) in (int, Status) and v in set(Status) for v in statuses):
        raise ValueError("invalid status code")
    table = _index(statuses)
    cells = {}
    for c, label in enumerate(CELLS):
        counts = Counter(v for (_, _, cell), v in table.items() if cell == c)
        cells[label] = {s.name.lower(): counts[s] for s in Status}
        cells[label]["complete_tasks"] = sum(
            all(table[i, r, c] == Status.VALID for r in range(2)) for i in range(len(TASKS))
        )
    return {
        "cells": cells,
        "han_vs_letter": _contrast(table, ((0, 1), (2, 3))),
        "zh_vs_en": _contrast(table, ((0, 2), (1, 3))),
    }


def repeat_counts(left: list[int | None], right: list[int | None]) -> list[list[int]]:
    """Per condition, count complete, both repeat-stable, and stable but different tasks."""
    if any(v is not None and (type(v) is not int or v not in range(4)) for v in [*left, *right]):
        raise ValueError("invalid semantic option")
    a, b = _index(left), _index(right)
    rows = []
    for c in range(4):
        complete = stable = different = 0
        for i in range(len(TASKS)):
            x, y, z, w = a[i, 0, c], a[i, 1, c], b[i, 0, c], b[i, 1, c]
            if None in (x, y, z, w):
                continue
            complete += 1
            if x == y and z == w:
                stable += 1
                different += int(x != z)
        rows.append([complete, stable, different])
    return rows


def plan(*, examples: bool = False, demo: bool = False) -> dict:
    data = dict(
        revision=REVISION,
        offline=True,
        requests_sent=0,
        tasks=len(TASKS),
        conditions=CELLS,
        repeats=2,
        slots=len(PANEL),
        diagnostic_only=True,
    )
    if examples:
        data["prompts"] = [{"key": q.key, "text": q.text} for q in PANEL]
    if demo:
        data["synthetic_only"] = summarize(
            [Status.TRUNCATED if q.cell % 2 and q.repeat else Status.VALID for q in PANEL]
        )
    return data
