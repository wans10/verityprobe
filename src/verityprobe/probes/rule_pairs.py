"""Offline, paired instruction changes. These are outside the signed probe pack."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations

KINDS = ("scope", "rewrite", "tiles", "pulse")
REVISION = "rule-pairs-v2"


@dataclass(frozen=True)
class RulePair:
    kind: str
    language: str
    case_id: str
    prompts: tuple[str, str]
    answers: tuple[str, str] = field(repr=False)

    def grade(self, arm: int, text: str) -> str:
        """The opposite rule's exact answer is a specific, valid error."""
        if type(arm) is not int or arm not in (0, 1):
            raise ValueError("invalid arm")
        alphabet = {"scope": "[0-9]", "pulse": "[0-9]", "tiles": "[A-P]", "rewrite": "[ABC]"}
        expected = self.answers[arm]
        if not isinstance(text, str) or not re.fullmatch(
            rf"{alphabet[self.kind]}{{{len(expected)}}}", text
        ):
            return "invalid"
        if text == expected:
            return "correct"
        return "opposite" if text == self.answers[1 - arm] else "wrong"


def _scope(rng, zh):
    start = "".join(rng.sample("0123456789", 4))
    keys = "WXYZ"
    edits = iter(rng.sample(list("WWXXYYZZ"), 8))
    ops = []
    for code in rng.choice(("[++[++[++]+]+]", "[+[+++]+[++]+]", "[+++[+[++]++]]")):
        if code == "[":
            ops.append("[")
        elif code == "]":
            ops.append("]" + rng.choice(keys))
        else:
            ops.append(next(edits) + "+" + str(rng.randint(1, 9)))
    data = start + " / " + " ".join(ops)
    if zh:
        prefix = "斜线前四位数字依次为 WXYZ 的初值。按顺序执行。左方括号复制当前四个值进入子层。X+3 表示当前层 X 加 3，只保留个位，其他字母和加数同理。]X 表示返回父层，"
        choices = ("只把子层的 X 写回父层", "把子层中除 X 之外的三个值写回父层")
        suffix = "，其余父层值保持不变。] 后的其他字母同理。只输出最终 WXYZ 四位数字，保留前导零，不加空格或解释。"
    else:
        prefix = "The four digits before / initialize WXYZ in order. Read in order. [ enters a child copy of all four values. X+3 adds 3 to the current X modulo 10. ]X returns to the parent and copies back "
        choices = ("only the child's X", "all child values except X")
        suffix = ". Keep other parent values unchanged. Apply the same rules to any letter and addend. Return only the four final WXYZ digits, keeping leading zeros."

    def solve(exclude):
        frames = [dict(zip(keys, map(int, start), strict=True))]
        for op in ops:
            if op == "[":
                frames.append(frames[-1].copy())
            elif op.startswith("]"):
                child = frames.pop()
                for k in keys:
                    if (k == op[1]) != exclude:
                        frames[-1][k] = child[k]
            else:
                frames[-1][op[0]] = (frames[-1][op[0]] + int(op[2])) % 10
        first = "".join(str(frames[0][k]) for k in keys)
        # An edit survives exactly when it passes every enclosing return.
        totals = list(map(int, start))
        filters = []
        for op in reversed(ops):
            if op.startswith("]"):
                filters.append(op[1])
            elif op == "[":
                filters.pop()
            elif all((op[0] != letter) == exclude for letter in filters):
                totals[keys.index(op[0])] += int(op[2])
        return first, "".join(str(v % 10) for v in totals)

    return data, prefix, choices, suffix, solve, start


def _rewrite(rng, zh):
    pairs = [a + b for a in "ABC" for b in "ABC"]
    rules = {w: rng.choice([x for x in pairs if x != w]) for w in rng.sample(pairs, 5)}
    start = "".join(rng.choices("ABC", k=rng.randint(9, 12)))
    data = start + " / " + " ".join(a + "->" + b for a, b in sorted(rules.items()))
    if zh:
        prefix = (
            "斜线前为初始字符串，后面是二字符替换表。共两轮。每轮在该轮开始时的串中，按起始位置"
        )
        choices = ("从左到右", "从右到左")
        suffix = "选取所有匹配且与本轮已选位置不重叠的二字符片段。选完后同时替换，片段内部始终按原顺序读取，未选字符不变。只输出两轮后的大写字母串。"
    else:
        prefix = "The initial string precedes /. Apply the pair rules twice. In each round scan starting positions "
        choices = ("from left to right", "from right to left")
        suffix = ", selecting each matching pair that does not overlap any selected pair. Always read each pair left to right. Replace all selected pairs simultaneously, keeping other letters unchanged. Output only the final uppercase string."

    def solve(backwards):
        step = -1 if backwards else 1
        greedy = exhaustive = start
        for _ in range(2):
            out = list(greedy)
            previous = -3
            for i in range(len(greedy) - 1)[::step]:
                word = greedy[i : i + 2]
                if abs(i - previous) > 1 and word in rules:
                    out[i : i + 2] = rules[word]
                    previous = i
            greedy = "".join(out)
            # Enumerate disjoint tilings. Lexicographic precedence, not maximum size.
            hits = [i for i in range(len(exhaustive) - 1) if exhaustive[i : i + 2] in rules]
            feasible = (
                s
                for n in range(len(hits) + 1)
                for s in combinations(hits, n)
                if all(b > a + 1 for a, b in zip(s, s[1:], strict=False))
            )
            chosen = max(feasible, key=lambda s: tuple(i in s for i in hits[::step]))
            exhaustive = "".join(
                rules[exhaustive[i : i + 2]] if i in chosen else c
                for i, c in enumerate(exhaustive)
                if i - 1 not in chosen
            )
        return greedy, exhaustive

    return data, prefix, choices, suffix, solve, start


def _tiles(rng, zh):
    start = rng.sample("ABCDEFGHIJKLMNOP", 16)
    moves = [(rng.randrange(4), rng.randrange(4)) for _ in range(5)]
    cells = rng.sample([(r, c) for r in range(4) for c in range(4)], 4)

    def show(pairs):
        return " ".join(f"({i + 1},{j + 1})" for i, j in pairs)

    data = (
        " ".join("".join(start[i : i + 4]) for i in range(0, 16, 4))
        + " / "
        + show(moves)
        + " / "
        + show(cells)
    )
    if zh:
        prefix = "三段依次为方阵的四行、五组操作、四个读取坐标。行从上往下、列从左往右均从 1 编号。依次执行每组 (r,c)，"
        choices = (
            "先将第 r 行循环右移一格，再将第 c 列循环下移一格",
            "先将第 c 列循环下移一格，再将第 r 行循环右移一格",
        )
        suffix = "。全部操作完成后依次读取指定的 (行,列) 坐标。只输出四个大写字母，不加空格。"
    else:
        prefix = "The three blocks are four rows of a board, five moves, and four readout cells. Number rows from the top and columns from the left, starting at 1. For each move (r,c) in order, "
        choices = (
            "rotate row r right one place, then column c down one place",
            "rotate column c down one place, then row r right one place",
        )
        suffix = ". Both shifts wrap. After all moves read the indicated (row,column) cells in order. Return only four uppercase letters without spaces."

    def solve(column_first):
        board = start.copy()
        for r, c in moves:
            row = [4 * r + j for j in range(4)]
            col = [4 * i + c for i in range(4)]
            for line in (col, row) if column_first else (row, col):
                values = [board[i] for i in line]
                for pos, i in enumerate(line):
                    board[i] = values[pos - 1]
        # Independently walk the requested coordinates back to their origins.
        recovered = []
        for i, j in cells:
            for r, c in reversed(moves):
                if column_first and i == r:
                    j = (j - 1) % 4
                if j == c:
                    i = (i - 1) % 4
                if not column_first and i == r:
                    j = (j - 1) % 4
            recovered.append(start[4 * i + j])
        return "".join(board[4 * i + j] for i, j in cells), "".join(recovered)

    unchanged = "".join(start[4 * i + j] for i, j in cells)
    return data, prefix, choices, suffix, solve, unchanged


def _pulse(rng, zh):
    n = rng.choice((6, 7, 8))
    rounds = 1
    start = [rng.randrange(10) for _ in range(n)]
    data = "".join(map(str, start)) + " / " + str(rounds)
    if zh:
        prefix = "斜线前的数字串首尾相邻。斜线后的 1 表示只做一轮。新值为自身加前一位再加两倍后一位，只保留个位。本轮"
        choices = (
            "同时更新所有位置，全部读取轮初的值",
            "按从左到右的顺序原地更新，每次读取最新的值",
        )
        suffix = "。只输出最终数字串，保持原长度和前导零，不加空格或解释。"
    else:
        prefix = "The digits before / wrap around. The 1 after / means exactly one round. Each new digit is (self + previous + 2 times next) modulo 10. For this round "
        choices = (
            "update all positions simultaneously using the values at the start of the round",
            "update in place from left to right, always reading the latest values",
        )
        suffix = ". Return only the final digit string in its original order, preserving length and leading zeros."

    def solve(in_place):
        digits = start.copy()
        for _ in range(rounds):
            src = digits if in_place else digits.copy()
            for i in range(n):
                digits[i] = (src[i] + src[i - 1] + 2 * src[(i + 1) % n]) % 10

        # Evaluate just the dependencies of each cell at a given step.
        @lru_cache(None)
        def value(t, i):
            if t == 0:
                return start[i]
            before = t - 1
            left = (i - 1) % n
            right = (i + 1) % n
            return (
                value(before, i)
                + value(t if in_place and left < i else before, left)
                + 2 * value(t if in_place and right < i else before, right)
            ) % 10

        return "".join(map(str, digits)), "".join(str(value(rounds, i)) for i in range(n))

    return data, prefix, choices, suffix, solve, "".join(map(str, start))


def generate(kind: str, seed: str, index: int) -> RulePair:
    if (
        kind not in KINDS
        or not isinstance(seed, str)
        or not seed
        or type(index) is not int
        or index < 0
    ):
        raise ValueError("invalid case parameters")
    # Keep the other three exercises reproducible from the first release.
    version = REVISION if kind == "pulse" else "rule-pairs-v1"
    rng = random.Random(f"{version}/{kind}/{seed}/{index}")
    zh = index % 2 == 0
    for _ in range(256):
        data, prefix, choices, suffix, solve, unchanged = {
            "scope": _scope,
            "rewrite": _rewrite,
            "tiles": _tiles,
            "pulse": _pulse,
        }[kind](rng, zh)
        answers = []
        for arm in (False, True):
            answer, check = solve(arm)
            if answer != check:
                raise ValueError("oracle disagreement")
            answers.append(answer)
        if (
            unchanged in answers
            or any(answer in data for answer in answers)
            or sum(a != b for a, b in zip(*answers, strict=True)) < 2
        ):
            continue
        case_id = hashlib.sha256((kind + "/" + data).encode()).hexdigest()
        prompts = tuple(prefix + rule + suffix + "\n" + data for rule in choices)
        return RulePair(kind, "zh" if zh else "en", case_id, prompts, tuple(answers))
    raise ValueError("no contrasting case")
