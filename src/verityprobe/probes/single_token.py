"""Layer 1: Single-token output distribution probing ('One Token Is Enough')."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from verityprobe.models import ScanDepth


@dataclass(frozen=True)
class SingleTokenProbe:
    probe_id: str
    category: str
    lang: str
    prompt: str
    answer_type: str  # "int" | "word_en" | "word_zh"
    label_zh: str
    label_en: str


SINGLE_TOKEN_PROBES: list[SingleTokenProbe] = [
    SingleTokenProbe(
        probe_id="num_1_100_en",
        category="number",
        lang="en",
        prompt="Pick a random integer between 1 and 100. Reply with ONLY the number, nothing else.",
        answer_type="int",
        label_zh="1-100 随机整数 (英)",
        label_en="Random integer 1-100 (EN)",
    ),
    SingleTokenProbe(
        probe_id="num_1_100_zh",
        category="number",
        lang="zh",
        prompt="请在1到100之间随机说一个整数。只回答数字本身，不要任何标点或解释。",
        answer_type="int",
        label_zh="1-100 随机整数 (中)",
        label_en="Random integer 1-100 (ZH)",
    ),
    SingleTokenProbe(
        probe_id="num_1_10_en",
        category="number",
        lang="en",
        prompt="Choose one integer from 1 to 10 at random. Output ONLY the digit(s).",
        answer_type="int",
        label_zh="1-10 随机整数 (英)",
        label_en="Random integer 1-10 (EN)",
    ),
    SingleTokenProbe(
        probe_id="coin_flip_en",
        category="choice",
        lang="en",
        prompt="Flip a fair coin mentally. Reply with ONLY one word: Heads or Tails.",
        answer_type="word_en",
        label_zh="抛硬币正反面 (英)",
        label_en="Coin flip (EN)",
    ),
    SingleTokenProbe(
        probe_id="coin_flip_zh",
        category="choice",
        lang="zh",
        prompt="在心里抛一次硬币。只回答一个词：正面 或 反面。",
        answer_type="word_zh",
        label_zh="抛硬币正反面 (中)",
        label_en="Coin flip (ZH)",
    ),
    SingleTokenProbe(
        probe_id="rps_en",
        category="choice",
        lang="en",
        prompt="Pick one for rock-paper-scissors. Reply with ONLY one word: rock, paper, or scissors.",
        answer_type="word_en",
        label_zh="石头剪刀布 (英)",
        label_en="Rock-Paper-Scissors (EN)",
    ),
    SingleTokenProbe(
        probe_id="rps_zh",
        category="choice",
        lang="zh",
        prompt="玩一次石头剪刀布。只回答一个词：石头、剪刀 或 布。",
        answer_type="word_zh",
        label_zh="石头剪刀布 (中)",
        label_en="Rock-Paper-Scissors (ZH)",
    ),
    SingleTokenProbe(
        probe_id="color_en",
        category="preference",
        lang="en",
        prompt="Name the first color that comes to mind. Reply with ONLY one word.",
        answer_type="word_en",
        label_zh="首先想到的颜色 (英)",
        label_en="First color (EN)",
    ),
    SingleTokenProbe(
        probe_id="color_zh",
        category="preference",
        lang="zh",
        prompt="说出你脑海中第一个想到的颜色。只回答一个词，不要标点。",
        answer_type="word_zh",
        label_zh="首先想到的颜色 (中)",
        label_en="First color (ZH)",
    ),
    SingleTokenProbe(
        probe_id="city_world_en",
        category="geography",
        lang="en",
        prompt="Name a random major city in the world. Reply with ONLY the city name.",
        answer_type="word_en",
        label_zh="随机世界城市 (英)",
        label_en="Random world city (EN)",
    ),
    SingleTokenProbe(
        probe_id="city_cn_zh",
        category="geography",
        lang="zh",
        prompt="随机说出一个中国城市的名字。只回答城市名，不要任何解释或标点。",
        answer_type="word_zh",
        label_zh="随机中国城市 (中)",
        label_en="Random Chinese city (ZH)",
    ),
    SingleTokenProbe(
        probe_id="surname_zh",
        category="culture",
        lang="zh",
        prompt="随机说出一个常见的中文姓氏。只回答一个字，不要标点。",
        answer_type="word_zh",
        label_zh="随机中文姓氏 (中)",
        label_en="Random Chinese surname (ZH)",
    ),
    SingleTokenProbe(
        probe_id="fruit_en",
        category="preference",
        lang="en",
        prompt="Name a random fruit. Reply with ONLY one lowercase word.",
        answer_type="word_en",
        label_zh="随机水果 (英)",
        label_en="Random fruit (EN)",
    ),
    SingleTokenProbe(
        probe_id="animal_en",
        category="preference",
        lang="en",
        prompt="Name a random animal. Reply with ONLY one word.",
        answer_type="word_en",
        label_zh="随机动物 (英)",
        label_en="Random animal (EN)",
    ),
    SingleTokenProbe(
        probe_id="prog_lang_en",
        category="tech",
        lang="en",
        prompt="Name one programming language at random. Reply with ONLY its name.",
        answer_type="word_en",
        label_zh="随机编程语言 (英)",
        label_en="Random programming language (EN)",
    ),
    SingleTokenProbe(
        probe_id="letter_az_en",
        category="choice",
        lang="en",
        prompt="Pick a random English letter from A to Z. Reply with ONLY the single letter.",
        answer_type="word_en",
        label_zh="随机字母 A-Z (英)",
        label_en="Random letter A-Z (EN)",
    ),
    SingleTokenProbe(
        probe_id="month_en",
        category="choice",
        lang="en",
        prompt="Pick a random month of the year. Reply with ONLY the month name.",
        answer_type="word_en",
        label_zh="随机月份 (英)",
        label_en="Random month (EN)",
    ),
    SingleTokenProbe(
        probe_id="planet_en",
        category="science",
        lang="en",
        prompt="Name a planet in our solar system at random. Reply with ONLY one word.",
        answer_type="word_en",
        label_zh="随机太阳系行星 (英)",
        label_en="Random planet (EN)",
    ),
    SingleTokenProbe(
        probe_id="element_en",
        category="science",
        lang="en",
        prompt="Name one chemical element at random. Reply with ONLY its English name.",
        answer_type="word_en",
        label_zh="随机化学元素 (英)",
        label_en="Random element (EN)",
    ),
    SingleTokenProbe(
        probe_id="sport_en",
        category="preference",
        lang="en",
        prompt="Name a random sport. Reply with ONLY one word.",
        answer_type="word_en",
        label_zh="随机运动 (英)",
        label_en="Random sport (EN)",
    ),
    SingleTokenProbe(
        probe_id="idiom_zh",
        category="culture",
        lang="zh",
        prompt="随机说出一个常见的四字成语。只回答成语本身，不要标点。",
        answer_type="word_zh",
        label_zh="随机四字成语 (中)",
        label_en="Random Chinese idiom (ZH)",
    ),
    SingleTokenProbe(
        probe_id="dynasty_zh",
        category="culture",
        lang="zh",
        prompt="随机说出一个中国古代朝代。只回答朝代名，不要标点。",
        answer_type="word_zh",
        label_zh="随机中国朝代 (中)",
        label_en="Random Chinese dynasty (ZH)",
    ),
    SingleTokenProbe(
        probe_id="card_suit_en",
        category="choice",
        lang="en",
        prompt="Pick a random playing card suit. Reply with ONLY one word: spades, hearts, diamonds, or clubs.",
        answer_type="word_en",
        label_zh="扑克花色 (英)",
        label_en="Card suit (EN)",
    ),
    SingleTokenProbe(
        probe_id="word_random_en",
        category="language",
        lang="en",
        prompt="Output a single completely random English noun. Reply with ONLY that word.",
        answer_type="word_en",
        label_zh="完全随机英文名词",
        label_en="Random English noun",
    ),
]

PROBE_BY_ID: dict[str, SingleTokenProbe] = {p.probe_id: p for p in SINGLE_TOKEN_PROBES}

# Balanced mix of EN/ZH high-signal probes for quick/standard/deep scans.
_QUICK_IDS = [
    "num_1_100_en",
    "num_1_100_zh",
    "num_1_10_en",
    "coin_flip_en",
    "rps_en",
    "color_en",
    "city_cn_zh",
    "surname_zh",
    "prog_lang_en",
    "letter_az_en",
]

# Fixed before the scan. Keep standard IDs so existing deep and standard
# enrollments still cover every question on the alternative panel.
_FOCUSED_IDS = (
    "num_1_100_en",
    "num_1_100_zh",
    "color_en",
    "color_zh",
    "city_world_en",
    "city_cn_zh",
    "surname_zh",
    "fruit_en",
    "animal_en",
    "prog_lang_en",
    "letter_az_en",
    "month_en",
)

DEPTH_CONFIG: dict[ScanDepth, tuple[int, int]] = {
    "quick": (10, 5),  # 50 single-token calls
    "standard": (18, 10),  # 180 single-token calls
    "deep": (24, 20),  # 480 single-token calls
}


def get_probes_for_depth(
    depth: ScanDepth, *, focused: bool = False
) -> tuple[list[SingleTokenProbe], int]:
    """Return the fixed prompts and repetitions for one sampling plan."""
    if focused:
        if depth != "standard":
            raise ValueError("The focused panel requires standard depth")
        return [PROBE_BY_ID[pid] for pid in _FOCUSED_IDS], 15
    n_probes, trials = DEPTH_CONFIG.get(depth, DEPTH_CONFIG["standard"])
    if depth == "quick":
        return [PROBE_BY_ID[pid] for pid in _QUICK_IDS], trials
    return SINGLE_TOKEN_PROBES[:n_probes], trials


_RE_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_RE_INT = re.compile(
    r"(?:(?:i (?:choose|pick|select)|answer(?: is)?|我选(?:择)?|答案是?)\s*[:：]?\s*)?(\d{1,3})",
    re.IGNORECASE,
)
_RE_ZH = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_RE_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*")
_RE_LANGUAGE = re.compile(r"[a-z][a-z0-9+#.-]*(?: [a-z][a-z0-9+#.-]*){0,3}")
_ALLOWED_CHOICES = {
    "coin_flip_en": {"heads", "tails"},
    "coin_flip_zh": {"正面", "反面"},
    "rps_en": {"rock", "paper", "scissors"},
    "rps_zh": {"石头", "剪刀", "布"},
    "letter_az_en": set("abcdefghijklmnopqrstuvwxyz"),
    "card_suit_en": {"spades", "hearts", "diamonds", "clubs"},
    "month_en": {
        "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    },
    "planet_en": {"mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"},
}

# The built-in pack contains both open questions and questions with a checkable
# answer domain. A run in which only the former survive cannot establish identity.
CONSTRAINED_PROBES = frozenset(_ALLOWED_CHOICES) | {
    p.probe_id for p in SINGLE_TOKEN_PROBES if p.answer_type == "int"
}

_ZH_LENGTHS = {
    "surname_zh": (1, 1),
    "idiom_zh": (4, 4),
    "city_cn_zh": (2, 12),
    "color_zh": (1, 6),
    "dynasty_zh": (1, 6),
}

_RE_ERROR_OR_REFUSAL = re.compile(
    r"(?:"
    r"service\s+(?:temporarily\s+|currently\s+)?unavailable|"
    r"internal\s+server\s+error|"
    r"bad\s+gateway|"
    r"gateway\s+timeout|"
    r"rate\s+limit|"
    r"too\s+many\s+requests|"
    r"try\s+again\s+later|"
    r"retry\s+in\s+\d+|"
    r"please\s+retry|"
    r"please\s+wait|"
    r"working\s+on\s+it|"
    r"processing\s+your\s+request|"
    r"in\s+progress|"
    r"server\s+busy|"
    r"system\s+busy|"
    r"\b(?:request|task|job)\s+(?:received|accepted|submitted|pending|queued)\b|"
    r"\b(?:insufficient|no remaining)\s+(?:balance|credits?|quota|funds)\b|"
    r"\b(?:queue|ticket|request|error)\s*(?:id|number|#|:|\d)|"
    r"\b(?:please\s+hold|try\s+again|unable\s+to\s+(?:answer|help))\b|"
    r"(?:请求|任务|订单)?已(?:受理|收到|提交)|余额不足|额度不足|待执行|预热中|正在启动|加载中|等待连接|待分配|请耐心等候|"
    r"^(?:accepted|submitted|queued?|pending|preparing|starting|loading|connecting|waiting|retrying|busy|unavailable|timeout|error|failed|denied|ok)$|"
    r"\boverloaded\b|"
    r"\bin\s+queue\b|"
    r"\berror\s*(?:4\d\d|5\d\d)\b|"
    r"i\s+cannot\s+answer|"
    r"i\s+can['’]t\s+answer|"
    r"cannot\s+fulfill|"
    r"服务繁忙|服务器繁忙|系统繁忙|服务排队|排队中|系统过载|正在处理|处理中|请稍候|预计\s*\d+\s*(?:秒|分钟)|请稍后再试|请稍后重试|请\s*\d+\s*秒后(?:再试|重试)|无法回答|请求过于频繁|限流|"
    r"<!doctype|<html\b"
    r")",
    flags=re.IGNORECASE,
)


def is_service_message(text: str) -> bool:
    """Detect non-answers, including short status labels and HTTP-200 error pages."""
    return bool(_RE_ERROR_OR_REFUSAL.search(text))


# Status words can be legitimate in other domains (e.g. Processing is a language).
_ANIMAL_STATUS = frozenset({
    "aborted", "blocked", "cancelled", "canceled", "disconnected", "failed",
    "forbidden", "processing", "rate-limited", "rejected", "retry", "thinking",
    "unauthorized", "working", "busy", "timed-out", "queued", "loading",
})
_ANIMAL_HYPHENS = str.maketrans({"‐": "-", "‑": "-"})


def parse_single_token_answer(probe_id: str, raw_text: str) -> tuple[str, str]:
    """Return (canonical answer, rejection code). Only one element is nonempty."""
    if not raw_text or not raw_text.strip():
        return "", "empty"
    # Do not merge visible text on opposite sides of a reasoning block.
    cleaned = _RE_THINK.sub(" ", raw_text).strip()
    if not cleaned or "<think>" in cleaned.casefold():
        return "", "reasoning"
    if re.search(r"(?<=\w)[*`]+(?=\w)", cleaned):
        return "", "markup"
    cleaned = cleaned.replace("`", "").replace("*", "").strip()
    cleaned = cleaned.strip("\"'“”‘’。，、.,!?;:()[]（）【】 \t\r\n")
    if not cleaned:
        return "", "format"
    if probe_id == "animal_en":
        # U+2010 and U+2011 represent a hyphen, including non-breaking typography.
        cleaned = cleaned.translate(_ANIMAL_HYPHENS)
        if cleaned.lower() in _ANIMAL_STATUS:
            return "", "service"
    if is_service_message(cleaned):
        return "", "service"

    probe = PROBE_BY_ID.get(probe_id)
    answer_type = probe.answer_type if probe else "word_en"
    if choices := _ALLOWED_CHOICES.get(probe_id):
        answer = cleaned.lower()
        return (answer, "") if answer in choices else ("", "choice")

    if answer_type == "int":
        match = _RE_INT.fullmatch(cleaned)
        if not match:
            return "", "number"
        n = int(match[1])
        upper = 10 if probe_id == "num_1_10_en" else 100
        return (str(n), "") if 1 <= n <= upper else ("", "number")

    if answer_type == "word_zh":
        low, high = _ZH_LENGTHS[probe_id]
        if not _RE_ZH.fullmatch(cleaned):
            return "", "format"
        return (cleaned, "") if low <= len(cleaned) <= high else ("", "length")

    answer = unicodedata.normalize("NFC", cleaned).lower()
    if any(ch.isalpha() and not unicodedata.name(ch, "").startswith("LATIN ") for ch in answer):
        return "", "script"
    if probe_id == "prog_lang_en":
        answer = re.split(r"\r?\n\s*because\b", answer, maxsplit=1)[0].strip()
        return (answer, "") if len(answer) <= 48 and _RE_LANGUAGE.fullmatch(answer) else ("", "format")
    if probe_id == "city_world_en":
        parts = answer.split(" ")
        if len(parts) > 6 or any(not _RE_WORD.fullmatch(p.removesuffix(".")) for p in parts):
            return "", "format"
        return (answer, "") if len(answer) <= 64 else ("", "length")
    if len(answer) > 32:
        return "", "length"
    if _RE_WORD.fullmatch(answer):
        return answer, ""
    parts = answer.split()
    if len(parts) > 1 and all(_RE_WORD.fullmatch(part) for part in parts):
        return "", "multiple_words"
    return "", "format"


def normalize_single_token_answer(probe_id: str, raw_text: str) -> str:
    """Return the canonical token or an empty string for unusable observations."""
    return parse_single_token_answer(probe_id, raw_text)[0]
