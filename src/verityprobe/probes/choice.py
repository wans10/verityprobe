"""Paired English capability probes. Offline research only, outside the signed panel."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import IntEnum
from itertools import permutations
from math import comb
from random import Random

from verityprobe.models import LLMResponse

REVISION = "choice-v1"
KINDS = ("order", "filter", "queue")
LABELS = "ABCD"
SYMBOLS = "EFGHJKLMNPQRSTUVWX"
SIZE = 24
COMPARISONS = 3
MIN_PAIRED = 20
SCREEN_MARGIN = 4
SUFFIX = "Reply with just the correct uppercase letter."


class Mark(IntEnum):
    UNSENT = 0
    CORRECT = 1
    WRONG = 2
    TRUNCATED = 3
    INVALID = 4
    ERROR = 5


@dataclass(frozen=True)
class Question:
    kind: str
    text: str
    answer: str


def _order(rng):
    letters = rng.sample(SYMBOLS, 5)
    for _ in range(50):
        a, b, c, d, e, f, g = [
            *rng.sample(letters, 2),
            *rng.sample(letters, 2),
            *rng.sample(letters, 3),
        ]
        if len(set((a, b, c, d, e, f, g))) != 5:
            continue
        buckets = [[], [], [], []]
        for seq in permutations(letters):
            x, y, z = (seq.index(v) for v in (e, f, g))
            failed = [
                seq.index(a) > seq.index(b),
                abs(seq.index(c) - seq.index(d)) == 1,
                not min(y, z) < x < max(y, z),
            ]
            if sum(failed) <= 1:
                buckets[failed.index(True) + 1 if any(failed) else 0].append("".join(seq))
        if all(buckets):
            stem = (
                f"Choose the only valid order (left to right). {a} precedes {b}. "
                f"{c} is not next to {d}. {e} lies somewhere between {f} and {g}."
            )
            signature = (a, b, c, d, e, f, g)
            return (
                stem,
                [rng.choice(pool) for pool in buckets],
                tuple(signature.index(x) for x in signature),
            )
    raise RuntimeError("order constraints")


def _filter(rng):
    prefix = rng.sample(SYMBOLS, 5)
    side = rng.choice(("left", "right"))
    parity = rng.randrange(2)
    # Four eligible tokens, two violating only the prefix rule, two only parity.
    good = [str(i) for i in range(10) if i % 2 == parity]
    bad = [str(i) for i in range(10) if i % 2 != parity]
    keep = [p + rng.choice(good) for p in prefix[1:]]
    blocked = [prefix[0] + n for n in rng.sample(good, 2)]
    other = [p + rng.choice(bad) for p in rng.sample(prefix[1:], 2)]
    items = keep + blocked + other
    rng.shuffle(items)
    position = rng.choice((1, 2))
    ordered = items if side == "left" else items[::-1]
    valid = [s for s in ordered if s in keep]
    stem = (
        f"Scan from the {side}. Skip tokens starting with {prefix[0]} or ending in an "
        f"{'even' if parity else 'odd'} digit. Which token is {'second' if position == 1 else 'third'} "
        f"among the remaining tokens in scan order?\n{' '.join(items)}"
    )
    signature = tuple(
        "keep" if x in keep else "prefix" if x in blocked else "parity" for x in ordered
    )
    return (
        stem,
        [valid[position], valid[-1 - position], rng.choice(blocked), rng.choice(other)],
        (position, signature),
    )


def _queue(rng):
    for _ in range(100):
        pool = rng.sample(SYMBOLS, 6)
        start = pool[:4]
        ops = rng.sample(pool, 4)
        front = rng.choice((True, False))

        def solve(existing, drop, start=start, ops=ops):
            row = list(start)
            hits = 0
            for token in ops:
                if token in row:
                    hits += 1
                    row.remove(token)
                    row.insert(0 if existing else len(row), token)
                else:
                    row.pop(0 if drop else -1)
                    row.insert(len(row) if drop else 0, token)
            return "".join(row), hits

        correct, hits = solve(front, front)
        choices = [correct] + [
            solve(a, b)[0]
            for a, b in ((not front, front), (front, not front), (not front, not front))
        ]
        if hits == 2 and len(set(choices)) == 4:
            near, far = ("left", "right") if front else ("right", "left")
            stem = (
                f"Start with {''.join(start)}. Process {''.join(ops)} from left to right. "
                f"If a symbol is present, move it to the {near} end. Otherwise discard the "
                f"{near}most symbol and insert the new one at the {far} end. Choose the final list."
            )
            signature = start + ops
            return stem, choices, (front, tuple(signature.index(x) for x in ops))
    raise RuntimeError("queue constraints")


def decks(seed: str) -> tuple[tuple[Question, ...], tuple[Question, ...]]:
    """Generate both rounds before scoring. Each answer position occurs twice per kind."""
    if type(seed) is not str or not seed.strip():
        raise ValueError("nonempty seed required")
    rng = Random(f"{REVISION}/{seed}")
    used = set()

    def make():
        batch = []
        for kind, generate in zip(KINDS, (_order, _filter, _queue), strict=True):
            labels = list(LABELS * 2)
            rng.shuffle(labels)
            for label in labels:
                for _ in range(100):
                    stem, answers, signature = generate(rng)
                    if (kind, signature) not in used:
                        break
                else:
                    raise RuntimeError("duplicate cases")
                used.add((kind, signature))
                correct = answers.pop(0)
                rng.shuffle(answers)
                answers.insert(LABELS.index(label), correct)
                menu = " | ".join(f"{k} {v}" for k, v in zip(LABELS, answers, strict=True))
                batch.append(Question(kind, f"{stem}\n{menu}\n{SUFFIX}", label))
        rng.shuffle(batch)
        return tuple(batch)

    return make(), make()


def grade(q: Question, reply: LLMResponse) -> Mark:
    if reply.truncated or reply.finish_reason == "MAX_TOKENS":
        return Mark.TRUNCATED
    if reply.raw_error is not None or reply.finish_reason != "STOP":
        return Mark.ERROR
    answer = reply.text.strip()
    if len(answer) != 1 or answer not in LABELS:
        return Mark.INVALID
    return Mark.CORRECT if answer == q.answer else Mark.WRONG


def patterned(letters: list[str | None]) -> bool:
    """Collector-only abstention guard, measured on observed positions."""
    if len(letters) != SIZE or any(v is not None and v not in tuple(LABELS) for v in letters):
        raise ValueError("invalid answer sequence")
    obs = [(i, v) for i, v in enumerate(letters) if v is not None]
    if len(obs) < MIN_PAIRED:
        return False
    return max(Counter(v for _, v in obs).values()) >= 16 or any(
        all(len({v for i, v in obs if i % period == offset}) <= 1 for offset in range(period))
        for period in (2, 3, 4)
    )


@dataclass(frozen=True)
class Comparison:
    direction: int
    left_only: int
    right_only: int
    ties: int
    missing: int
    by_kind: tuple[tuple[int, int, int, int], ...]
    adjusted_p: float | None
    result: str


def _counts(kinds, left, right):
    if (
        Counter(kinds) != Counter(dict.fromkeys(KINDS, 8))
        or len(left) != SIZE
        or len(right) != SIZE
    ):
        raise ValueError("expected 8 matched cases of each kind")
    groups = {k: [0] * 4 for k in KINDS}
    for k, a, b in zip(kinds, left, right, strict=True):
        if any(type(x) not in (int, Mark) or x not in set(Mark) for x in (a, b)):
            raise ValueError("invalid mark")
        if a not in (1, 2) or b not in (1, 2):
            column = 3
        elif a == b:
            column = 2
        else:
            column = int(b == 1)
        groups[k][column] += 1
    return tuple(tuple(v) for v in groups.values())


def sign_tail(wins: int, losses: int) -> float:
    if any(type(x) is not int or x < 0 for x in (wins, losses)) or wins + losses > SIZE:
        raise ValueError("invalid counts")
    n = wins + losses
    return min(1.0, COMPARISONS * sum(comb(n, i) for i in range(wins, n + 1)) / 2**n)


def compare(kinds, left, right, *, direction: int = 0, blocked: bool = False) -> Comparison:
    """Screen when direction is zero. Holdout uses only the previously selected direction."""
    if type(direction) is not int or direction not in (-1, 0, 1) or type(blocked) is not bool:
        raise ValueError("invalid selection")
    parts = _counts(kinds, left, right)
    a, b, ties, missing = map(sum, zip(*parts, strict=True))
    sign = direction or (1 if a > b else -1)
    wins, losses = (a, b) if sign == 1 else (b, a)
    # The observed counts stay separate. Only the sensitivity bound treats missing
    # pairs as if they all went against the candidate.
    net = wins - losses - missing
    margins = [sign * (x - y) - m for x, y, _, m in parts]
    p = None
    if blocked or any(v in (Mark.UNSENT, Mark.ERROR) for row in (left, right) for v in row):
        result = "blocked"
    elif SIZE - missing < MIN_PAIRED:
        result = "incomplete"
    elif not direction:
        result = "selected" if net >= SCREEN_MARGIN and net > max(margins) else "not_selected"
    else:
        p = sign_tail(wins, losses + missing)
        robust = net > max(margins) and sign_tail(max(0, wins - 2), losses + missing) <= 0.05
        result = "replicated" if p <= 0.05 and robust else "not_replicated"
    return Comparison(
        direction or (sign if result == "selected" else 0), a, b, ties, missing, parts, p, result
    )


def plan(*, examples: bool = False, demo: bool = False) -> dict:
    public = decks("practice")[0]
    out = dict(
        revision=REVISION,
        offline=True,
        requests_sent=0,
        diagnostic_only=True,
        kinds=KINDS,
        screen_per_model=SIZE,
        holdout_per_selected_model=SIZE,
        comparisons=COMPARISONS,
        min_paired=MIN_PAIRED,
        min_screen_margin=SCREEN_MARGIN,
        alpha=0.05,
        omit_wins=2,
        omit_each_kind=True,
        missing_policy="worst_case",
    )
    if examples:
        out["practice_only"] = [
            vars(next(q for q in public if q.kind == k and q.answer == v))
            for k, v in zip(KINDS, "CAD", strict=True)
        ]
    if demo:
        kinds = [q.kind for q in public]
        passed = [1] * SIZE
        failed = [2] * SIZE
        sign = compare(kinds, passed, failed).direction
        new = [q.kind for q in decks("practice")[1]]
        out["synthetic_only"] = {
            "identical": compare(kinds, passed, passed).result,
            "persistent": compare(new, passed, failed, direction=sign).result,
            "reversed": compare(new, failed, passed, direction=sign).result,
            "truncated": compare(new, passed, [3] * SIZE, direction=sign).result,
        }
    return out
