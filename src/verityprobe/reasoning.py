"""Optional reasoning-token corroboration for one fixed Responses pair.

The local ranges are deliberately separate from enrollment and signed releases.
A result can describe agreement with an existing short-answer candidate only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import httpx

from verityprobe.coded import CodedRow
from verityprobe.probes.reasoning_tasks import NAMES, Candidate, candidates
from verityprobe.providers import ReferenceSettingsError, RequestStopped
from verityprobe.request_failure import classify_failure, describe_failure

MODELS = ("gpt-6-luna", "gpt-6.3-astra")
RANGE_SHA = "f5b2d0c819dfa16b3101ccdc4448467068101853ccd58c4a86acd020d43ddb67"
TASK_SHA = "84663d57178203c0302916002ab95e6cafded7db10d1850ae9e95190be352a48"
LIMIT = 12
TOKEN_STOP = 20_000
SETTINGS = {
    "api_mode": "responses",
    "reasoning_effort": "low",
    "supports_temperature": False,
    "min_tokens_single": 256,
    "token_param": "max_output_tokens",
}


@dataclass(frozen=True)
class Range:
    inputs: int
    luna: tuple[int, int]
    astra: tuple[int, int]


def _path():
    configured = os.environ.get("VERITYPROBE_REASONING_RANGES")
    if configured is not None:
        return Path(configured)
    # Source checkouts only. Never discover settings in the caller's working directory.
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    return root / "dist" / "reasoning-ranges.json"


@lru_cache(maxsize=1)
def tasks():
    panel = tuple(t for t in candidates("transfer-01") if t.variant < 3)
    data = [[t.name, t.variant, t.prompt, t.answer] for t in panel]
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    if len(panel) != LIMIT or hashlib.sha256(raw).hexdigest() != TASK_SHA:
        raise ValueError("task mismatch")
    # Same order as in the channel comparison. Interleave task types.
    return tuple(sorted(panel, key=lambda t: (t.variant, NAMES.index(t.name))))


def load_ranges():
    """Consume only the reviewed, aggregate-only private file. No user-provided URLs."""
    try:
        path = _path()
        if path is None or not path.is_absolute() or path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096 or hashlib.sha256(raw).hexdigest() != RANGE_SHA:
            return None
        obj = json.loads(raw)
        if (
            set(obj) != {"version", "models", "date", "settings", "ranges"}
            or obj["version"] != 1
            or obj["date"] != "2026-12-25"
            or obj["models"] != list(MODELS)
            or obj["settings"] != "responses-low-2048"
            or set(obj["ranges"]) != set(NAMES)
        ):
            return None
        result = {}
        for name, row in obj["ranges"].items():
            if type(row) is not list or len(row) != 5 or not all(type(v) is int for v in row):
                return None
            tokens, a, b, c, d = row
            if not (
                0 < tokens <= 1_000_000 and 0 <= c <= d < a <= b <= 2048 and a + 1 >= 2 * (d + 1)
            ):
                return None
            result[name] = Range(tokens, (a, b), (c, d))
        tasks()
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return None


def require_ranges(pair):
    if (
        not pair
        or len(pair) != 2
        or {p.model_id for p in pair} != set(MODELS)
        or any(
            p.provider != "openai"
            or p.family != "openai"
            or p.sampling_settings != SETTINGS
            or not p.single_token
            or not all(
                isinstance(r, CodedRow) and r._release_version == 2 for r in p.single_token.values()
            )
            for p in pair
        )
    ):
        raise ReferenceSettingsError(
            "推理用量复核仅适用于 V2 签名库中的 Luna 与 Astra 双型号对照。"
        )
    ranges = load_ranges()
    if not ranges:
        raise ReferenceSettingsError("缺少匹配的私有用量范围文件，已在请求前停止。")
    return ranges


def classify(bounds: Range, tokens: int):
    """Preserve the exploratory rule. Never use a model alias or a correctness label."""
    if type(tokens) is not int or not 0 <= tokens <= 2048:
        return None
    hits = [
        m
        for m, (lo, hi) in zip(MODELS, (bounds.luna, bounds.astra), strict=True)
        if lo + 1 <= 2 * (tokens + 1) and tokens + 1 <= 2 * (hi + 1)
    ]
    return hits[0] if len(hits) == 1 else None


def _unique(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError("duplicate key")
        result[k] = v
    return result


def _integer(n, low, high):
    return type(n) is int and low <= n <= high


def _answer(data):
    if "output" not in data:
        text = data.get("output_text")
    else:
        parts = data["output"]
        if not isinstance(parts, list) or not all(isinstance(m, dict) for m in parts):
            return None
        messages = [m for m in parts if m.get("type") != "reasoning"]
        if len(messages) != 1:
            return None
        msg = messages[0]
        content = msg.get("content")
        if (
            msg.get("type") != "message"
            or msg.get("role") != "assistant"
            or msg.get("status") != "completed"
            or not isinstance(content, list)
            or len(content) != 1
            or not isinstance(content[0], dict)
            or content[0].get("type") != "output_text"
        ):
            return None
        text = content[0].get("text")
        if "output_text" in data and data["output_text"] != text:
            return None
    if isinstance(text, str) and re.fullmatch(r"0|[1-9][0-9]{0,5}", text.strip()):
        return text.strip()
    return None


class Observations:
    def __init__(self, ranges, candidate):
        self.ranges = ranges
        self.candidate = candidate
        self.requests = self.metered = self.inputs = self.outputs = self.reasoning = 0
        self.details = 0
        self.excluded = Counter()
        self.votes = {k: Counter() for k in NAMES}
        self._ids = set()
        self._answers = Counter()
        self._counts = set()
        self._opposite_task: tuple[str, int] | None = None

    def add(self, task: Candidate, raw):
        """Return a safe stop reason, or continue. Keep no reply text in the report."""
        try:
            data = json.loads(raw, object_pairs_hook=_unique)
        except (ValueError, TypeError, RecursionError):
            return "malformed"
        if not isinstance(data, dict):
            return "malformed"
        u = data.get("usage")
        if not isinstance(u, dict):
            return "missing_usage"
        a, b = u.get("input_tokens"), u.get("output_tokens")
        if not _integer(a, 1, 1_000_000) or not _integer(b, 0, 2048):
            return "invalid_usage"
        total = u.get("total_tokens", a + b)
        if not _integer(total, a + b, a + b):
            return "invalid_usage"
        # Valid billing counters survive missing or inconsistent details, duplicates and truncation.
        self.inputs += a
        self.outputs += b
        self.metered += 1
        cache = u.get("input_tokens_details")
        if cache is not None and (
            not isinstance(cache, dict) or not _integer(cache.get("cached_tokens", 0), 0, a)
        ):
            return "invalid_usage"
        detail = u.get("output_tokens_details")
        if detail is None or isinstance(detail, dict) and detail.get("reasoning_tokens") is None:
            return "missing_detail"
        if not isinstance(detail, dict) or not _integer(detail.get("reasoning_tokens"), 0, b):
            return "invalid_usage"
        count = detail["reasoning_tokens"]
        self.details += 1
        self.reasoning += count
        if self.ranges[task.name].inputs != a:
            return "input_shift"
        rid = data.get("id")
        if not isinstance(rid, str) or not rid.strip() or len(rid) > 512 or rid in self._ids:
            return "request_id"
        self._ids.add(rid)
        if data.get("error"):
            return "malformed"
        if data.get("status") == "incomplete":
            info = data.get("incomplete_details")
            capped = isinstance(info, dict) and info.get("reason") == "max_output_tokens"
            self.excluded["truncated" if capped else "invalid"] += 1
            return None
        if data.get("status") != "completed" or data.get("incomplete_details"):
            return "malformed"
        text = _answer(data)
        if text is None:
            self.excluded["invalid"] += 1
            return None
        if count == b:
            return "invalid_usage"
        self._answers[text] += 1
        if self._answers[text] >= 4:
            return "template"
        self.record_vote(task, count)
        return None

    def record_vote(self, task: Candidate, count: int) -> None:
        """Record one eligible measurement using the local task, never the response label."""
        self._counts.add(count)
        choice = classify(self.ranges[task.name], count)
        if choice is None:
            self.excluded["ambiguous"] += 1
        elif choice == self.candidate:
            self.votes[task.name]["matching"] += 1
        else:
            self.votes[task.name]["opposite"] += 1
            self._opposite_task = (task.name, task.variant + 1)

    def result(self, reason=None):
        counts = sum(self.votes.values(), Counter())
        n = sum(counts.values())
        status = "limited"
        if reason == "no_candidate":
            status = "skipped"
        if not reason:
            if self.requests != LIMIT or n < 8:
                reason = "insufficient"
            elif len(self._counts) < 3:
                reason = "flat_usage"
            else:
                # At least three types must each contribute two votes. Allow
                # one noisy result, but withhold the direction on two opposing
                # tasks, even when those tasks are from different groups.
                for side, other, verdict in (
                    ("matching", "opposite", "consistent"),
                    ("opposite", "matching", "divergent"),
                ):
                    if counts[other] <= 1 and sum(c[side] >= 2 for c in self.votes.values()) >= 3:
                        status = verdict
                        break
                else:
                    reason = "conflict"
        result = {
            "status": status,
            "reason": reason,
            "requests": self.requests,
            "metered": self.metered,
            "input_tokens": self.inputs,
            "output_tokens": self.outputs,
            "reasoning_tokens": self.reasoning
            if self.details and self.details == self.requests
            else None,
            "reasoning_reported": self.details,
            "matching": counts["matching"],
            "opposite": counts["opposite"],
            "decisive": n,
            "excluded": dict(self.excluded),
            "by_task": {k: dict(x) for k, x in self.votes.items()},
        }
        # A lone opposing vote warrants review even when the panel still agrees.
        # Never suggest a particular question from a stopped or inconclusive run.
        if status == "consistent" and counts["opposite"] == 1 and self._opposite_task:
            name, question = self._opposite_task
            result["review"] = {"reason": "single_opposite", "task": name, "question": question}
        return result


async def check(client, endpoint, candidate, ranges, on_progress):
    """One extra panel only after an eligible short-answer result."""
    observed = Observations(ranges, candidate)
    if candidate not in MODELS:
        return observed.result("no_candidate")
    return await run_panel(
        client.reasoning_probe, endpoint, observed, tasks(), TOKEN_STOP, LIMIT - 8, on_progress
    )


async def run_panel(probe, endpoint, observed, questions, stop, max_excluded, on_progress):
    """Serial supplementary sampling. Only a complete eligible panel may give a direction."""
    reason = None
    failure = None
    for task in questions:
        if observed.inputs + observed.outputs >= stop:
            reason = "budget"
            break
        observed.requests += 1
        try:
            raw = await probe(endpoint, task.prompt)
        except RequestStopped:
            raise
        except (httpx.HTTPError, ValueError, OSError, TimeoutError) as exc:
            reason = "request"
            category, status = classify_failure(exc)
            failure = {
                "category": category,
                "http_status": status,
                "attempt": observed.requests,
                "task": task.name,
                "question": task.variant + 1,
            }
        else:
            reason = observed.add(task, raw)
        on_progress(observed.requests)
        if reason:
            break
        if sum(observed.excluded.values()) > max_excluded:
            reason = "insufficient"
            break
    result = observed.result(reason)
    if failure:
        result["failure"] = failure
    return result


_NOTES = {
    "no_candidate": ("短答证据不足，未追加请求", "No short-answer candidate. No extra requests"),
    "missing_usage": ("缺少用量记录，已停发", "Usage not reported. Stopped"),
    "missing_detail": ("缺少推理明细，已停发", "Missing reasoning counts. Stopped"),
    "invalid_usage": ("用量计数异常，已停发", "Invalid usage counters. Stopped"),
    "input_shift": (
        "输入计数与实验设置不匹配，已停发",
        "Input counts differ from the reference. Stopped",
    ),
    "malformed": ("响应格式异常，已停发", "Malformed response. Stopped"),
    "request_id": (
        "响应编号缺失、异常或重复，已停发",
        "Missing, invalid or repeated response ID. Stopped",
    ),
    "template": ("跨题重复回答过多，已停发", "Repeated answers across tasks. Stopped"),
    "flat_usage": ("推理计数变化过少", "Too little variation in reasoning counts"),
    "flat_reference": (
        "所匹配的基准输出计数完全相同，缺少可验证的变化范围",
        "The matching reference has no observed variation in output counts",
    ),
    "request": ("额外请求失败，未重试", "Extra request failed without retry"),
    "budget": ("已达到附加用量停发阈值", "Supplementary token stop reached"),
    "insufficient": ("可区分的完整样本不足", "Too few usable, distinctive results"),
    "conflict": ("各题型证据不足或相互矛盾", "Task groups disagree or lack coverage"),
    "invalid": ("回答格式无效，已停发", "Invalid answer format. Stopped"),
    "truncated": ("回答被截断，已停发", "Truncated answer. Stopped"),
    "ambiguous": ("输出用量无法区分两款，已停发", "No distinctive output range. Stopped"),
    "consistent": ("用量整体偏向短答候选", "Usage favors the short-answer candidate"),
    "divergent": (
        "用量与短答候选有差异，建议复测",
        "Usage differs from the short-answer candidate. Retest",
    ),
}


_TASK_LABELS = {
    "schedule": ("排程", "Scheduling"),
    "queue": ("优先队列", "Queue"),
    "grid": ("网格路径", "Grid paths"),
    "ledger": ("订单对账", "Order reconciliation"),
}


def describe(info, *, english=False):
    note = _NOTES[info["reason"] or info["status"]][int(english)]
    if info["status"] == "skipped":
        return note + ("." if english else "。")
    native = info.get("metric") == "total_output"
    if native and info["reason"] == "flat_usage":
        note = (
            "Identical output counts cannot distinguish a model from a fixed-length reply"
            if english else "输出计数完全相同，不能排除固定长度短答"
        )
    if native and info["reason"] == "conflict":
        note = (
            "Questions point in different directions. Retest independently"
            if english else "不同题目的输出用量方向不一致，建议独立复测"
        )
    if review := info.get("review"):
        label = _TASK_LABELS[review["task"]][int(english)]
        number = review["question"]
        note += (
            f". {label} question {number} favored the other model. "
            "Normal variation can cause this. Retest independently with the same settings"
            if english
            else f"。{label}第 {number} 题的用量偏向另一款。正常波动也可能造成这种差异，建议按相同设置独立复测"
        )
    if failure := info.get("failure"):
        category = describe_failure(
            failure["category"], failure["http_status"], english=english
        )
        label = _TASK_LABELS[failure["task"]][int(english)]
        number = failure["question"]
        note = (
            f"{label} question {number} failed ({category}). No retry"
            if english
            else f"{label}第 {number} 题失败（{category}），未重试"
        )
    calls, known = info["requests"], info["metered"]
    if calls > known:
        note += (
            f". Usage unknown for {calls - known} request(s). Charges may apply"
            if english
            else f"。有 {calls - known} 次请求用量未知，可能计费"
        )
    matching, other = info["matching"], info["opposite"]
    spend = info["input_tokens"] + info["output_tokens"]
    clipped = info["excluded"].get("truncated", 0)
    limited = info["status"] == "limited"
    detail = info["reasoning_tokens"]
    usage_note = (
        (f"including {detail:,} reasoning tokens" if english else f"其中推理用量 {detail:,} Token")
        if detail is not None
        else ("reasoning total unavailable" if english else "推理总量未知")
    )
    if native:
        score = f"{info['correct']}/{info['answered']}" if info["answered"] else "—"
        if english:
            note += (
                f". Compared total output. {score} valid answers correct. "
                "Only one task type was sampled. Correctness does not vote"
            )
        else:
            note += (
                f"。按总输出用量比较，有效作答中答对 {score}。"
                "仅测一种题型，样本有限，答题正误不参与方向判断"
            )
    if native and limited:
        if english:
            return (
                f"Inconclusive. {note}. {calls} extra requests, {known} metered, "
                f"{spend:,} reported tokens. No overall direction. Usage cannot prove identity."
            )
        return (
            f"无法判断。{note}。追加 {calls} 次请求，{known} 次用量可核算，"
            f"已报告 {spend:,} Token。未给出整体方向，用量不能证明型号。"
        )
    if english:
        parts = [
            ("Inconclusive. " if limited else "") + note,
            f"{calls} extra requests, {known} metered, {spend:,} reported tokens ({usage_note})",
            f"{matching} agree, {other} differ, {clipped} truncated",
            "Usage can be rewritten. Minority routing may go undetected. This cannot prove identity",
        ]
        return ". ".join(parts) + "."
    return (
        ("无法判断。" if limited else "")
        + note
        + f"。追加 {calls} 次请求，{known} 次用量可核算，已报告 {spend:,} Token（{usage_note}）。"
        f"{matching} 题一致，{other} 题偏向另一款，{clipped} 题截断。"
        "用量可能被改写，少量分流可能漏检，不能证明型号。"
    )
