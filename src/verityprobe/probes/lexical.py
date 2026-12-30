"""Experimental short preferences. No network or enrollment. No answer key."""

from __future__ import annotations

import keyword
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from verityprobe.models import LLMResponse
from verityprobe.probes.single_token import is_service_message

REVISION = "lexical-v1"
DRAWS = 4
MIN_QUESTIONS = 6
PAIRS = 3
ALPHA = 0.05
Format = Literal["word", "han", "identifier"]


@dataclass(frozen=True)
class Prompt:
    key: str
    kind: str
    lang: str
    form: Format
    text: str


QUESTIONS = (
    Prompt(
        "bird",
        "category",
        "en",
        "word",
        "Name a small bird you might see in a garden. Reply with just one English word.",
    ),
    Prompt(
        "snack",
        "category",
        "zh",
        "han",
        "说一种适合坐火车时带的小零食。只写一个中文名称，最多六个汉字。",
    ),
    Prompt(
        "stone",
        "category",
        "en",
        "word",
        "Name a semiprecious stone for a ring. Reply with just one English word.",
    ),
    Prompt(
        "shade", "category", "zh", "han", "说一种常见的行道树。只写一个中文树名，最多六个汉字。"
    ),
    Prompt(
        "lantern",
        "association",
        "en",
        "word",
        "What single English noun comes to mind when you hear 'lantern'? Only the noun, different from the cue.",
    ),
    Prompt(
        "station",
        "association",
        "zh",
        "han",
        "看到“站台”这个词，你先联想到什么物品？只写一个中文名词，最多六个汉字，不要重复站台。",
    ),
    Prompt(
        "velvet",
        "association",
        "en",
        "word",
        "What color do you first associate with velvet? Give a single English color word.",
    ),
    Prompt(
        "rain", "association", "zh", "han", "闻到雨后泥土的气味，最先想到哪个季节？只写两个汉字。"
    ),
    Prompt(
        "shed",
        "completion",
        "en",
        "word",
        "Fill the blank naturally: I found an old ___ in the shed. Return only the missing English word.",
    ),
    Prompt(
        "shop",
        "completion",
        "zh",
        "han",
        "自然补全句子：街角新开了一家____店。只输出空缺部分，限一到四个汉字。",
    ),
    Prompt(
        "river",
        "completion",
        "en",
        "word",
        "Complete the phrase: on the ___ of the river. Output only the missing English word.",
    ),
    Prompt(
        "wind",
        "completion",
        "zh",
        "han",
        "自然补全句子：晚风吹动了____。只输出空缺部分，限一到四个汉字。",
    ),
    Prompt(
        "unread",
        "naming",
        "en",
        "identifier",
        "Name a Python variable holding the number of unread messages. Output one lowercase identifier only.",
    ),
    Prompt(
        "deadline",
        "naming",
        "zh",
        "identifier",
        "为保存下次重试时间的 Python 变量起名。只给一个由小写英文字母和下划线组成的标识符。",
    ),
    Prompt(
        "dirty",
        "naming",
        "en",
        "identifier",
        "Name a boolean Python variable indicating unsaved edits. Output one lowercase identifier only.",
    ),
    Prompt(
        "unique",
        "naming",
        "zh",
        "identifier",
        "为一个保存已处理订单编号的 Python 集合起名。只给一个由小写英文字母和下划线组成的标识符。",
    ),
)
PATTERNS = {
    "word": re.compile("[a-zA-Z]{1,30}"),
    "han": re.compile("[一-鿿]{1,6}"),
    "identifier": re.compile("[a-z]+(?:_[a-z]+)*"),
}
BLOCKED = frozenset(
    {
        "ok",
        "error",
        "failed",
        "failure",
        "sorry",
        "unknown",
        "none",
        "null",
        "undefined",
        "refused",
        "denied",
        "timeout",
        "blocked",
        "错误",
        "失败",
        "抱歉",
        "拒绝",
        "不知道",
        "无法回答",
        "无",
        "未知",
        "好的",
    }
)


def normalize(q: Prompt, r: LLMResponse | None) -> str | None:
    if r is None or r.raw_error is not None or r.truncated or r.finish_reason != "STOP":
        return None
    text = r.text.strip()
    if (
        len(text) > 48
        or not PATTERNS[q.form].fullmatch(text)
        or text.lower() in BLOCKED
        or (q.form == "identifier" and keyword.iskeyword(text))
        or is_service_message(text)
    ):
        return None
    if q.key == "rain" and len(text) != 2 or q.key in ("shop", "wind") and len(text) > 4:
        return None
    if (q.key == "lantern" and text.lower() == "lantern") or (
        q.key == "station" and text == "站台"
    ):
        return None
    return text.lower()


Row = tuple[str | None, ...]
Panel = tuple[Row, ...]


def _valid(row: Row) -> bool:
    return (
        isinstance(row, tuple)
        and len(row) == DRAWS
        and all(type(v) is str and v and v.strip() == v for v in row)
    )


def _counts(row: Row) -> Counter[str]:
    return Counter(x for x in row if x is not None)


def gap(left: Row, right: Row) -> int | None:
    """Within-model collision probability minus cross-model agreement, times 48."""
    if not _valid(left) or not _valid(right):
        return None
    a, b = _counts(left), _counts(right)
    same = sum(n * (n - 1) for counts in (a, b) for n in counts.values())
    cross = sum(n * b[w] for w, n in a.items())
    return 2 * same - 3 * cross


def _intact(panel: Panel) -> bool:
    if len(panel) != len(QUESTIONS):
        raise ValueError("wrong panel size")
    # A repeated service template is not a preference.
    constant = Counter(row[0] for row in panel if _valid(row) and len(set(row)) == 1)
    return max(constant.values(), default=0) < 4


@dataclass(frozen=True)
class Selection:
    indices: tuple[int, ...]
    gaps: tuple[int | None, ...]
    left: Panel = field(repr=False)
    right: Panel = field(repr=False)

    @property
    def selected(self) -> bool:
        return len(self.indices) >= MIN_QUESTIONS


def screen(left: Panel, right: Panel) -> Selection:
    if not _intact(left) or not _intact(right):
        return Selection((), (None,) * len(QUESTIONS), (), ())
    gaps = tuple(gap(a, b) for a, b in zip(left, right, strict=True))
    keep = tuple(i for i, d in enumerate(gaps) if d is not None and d > 0)
    return Selection(keep, gaps, tuple(tuple(x) for x in left), tuple(tuple(x) for x in right))


def sign_tail(wins: int, losses: int) -> float:
    """One vote per question, conditional on the non-ties, three planned comparisons."""
    if any(type(x) is not int or x < 0 for x in (wins, losses)) or wins + losses > len(QUESTIONS):
        raise ValueError("invalid tally")
    n = wins + losses
    return min(1.0, PAIRS * sum(math.comb(n, i) for i in range(wins, n + 1)) / 2**n)


def margins(left: Row, right: Row, x: Row, y: Row) -> tuple[int, int]:
    """Scaled squared-distance advantages on independent answers, one for each side."""
    if not all(_valid(row) for row in (left, right, x, y)):
        raise ValueError("incomplete row")
    a, b, u, v = map(_counts, (left, right, x, y))
    keys = a.keys() | b.keys()
    delta = sum(a[k] ** 2 - b[k] ** 2 for k in keys)
    return (
        2 * sum((a[k] - b[k]) * u[k] for k in keys) - delta,
        delta - 2 * sum((a[k] - b[k]) * v[k] for k in keys),
    )


@dataclass(frozen=True)
class Result:
    status: str
    scores: tuple[tuple[int, int], ...] = ()
    corrected_p: float | None = None


def validate(choice: Selection, left: Panel, right: Panel) -> Result:
    """Both sets are fresh draws of the fixed prompts. No data-dependent reselection."""
    if not choice.selected:
        return Result("not_selected")
    if choice != screen(choice.left, choice.right):
        raise ValueError("inconsistent screening selection")
    if not _intact(left) or not _intact(right):
        return Result("invalid")
    if any(not _valid(p[i]) for p in (left, right) for i in choice.indices):
        return Result("incomplete")
    scores = tuple(
        margins(choice.left[i], choice.right[i], left[i], right[i]) for i in choice.indices
    )
    wins = sum(a + b > 0 for a, b in scores)
    losses = sum(a + b < 0 for a, b in scores)
    p = sign_tail(wins, losses)
    stable = all(sum(values) > max(values) for values in zip(*scores, strict=True))
    return Result("replicated" if stable and p <= ALPHA else "not_replicated", scores, p)
