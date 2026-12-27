"""Long tasks for signed pairs. No network, credentials or response text in a panel."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from statistics import fmean

from verityprobe.models import LLMResponse
from verityprobe.probes.behavior_checks import check_behavior, exclusion_reason
from verityprobe.probes.behavioral import BEHAVIORAL_PROBES, extract_stylometry_features
from verityprobe.probes.hard_probes import (
    _parse_strict_json_obj,
    evaluate_hard_probe,
    get_hard_probes_for_depth,
)
from verityprobe.task_coverage import BEHAVIOR_IDS, MIN_BEHAVIOR, MIN_HARD

REPEATS = 3
TASKS = (*BEHAVIORAL_PROBES, *get_hard_probes_for_depth("standard"))
HARD_IDS = frozenset(t.probe_id for t in TASKS) - BEHAVIOR_IDS
FEATURES = tuple(sorted(extract_stylometry_features({"test": "a"})))
EXCLUSIONS = {"truncated", "empty", "error", "service", "missing_usage", "meter_shift"}
GROUPS = {"behavior": (BEHAVIOR_IDS, MIN_BEHAVIOR), "hard": (HARD_IDS, MIN_HARD)}
SCORES = {
    "long_context_multi_needle": {0, 0.3333, 0.6667, 1},
    "adversarial_logic_trap": {0, 1},
    "multi_constraint_strict": {round(i / 6, 4) for i in range(7)},
    "subtle_code_bug_audit": {0, 0.25, 0.3333, 0.5, 0.6667, 0.75, 1},
}


def _require(ok):
    if not ok:
        raise ValueError("invalid_task_panel")


def _digest(data):
    raw = json.dumps(
        data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def task_limit(provider, pid):
    """Mirror the fixed signed-pair budgets. Integration tests check the actual wire."""
    if provider == "anthropic":
        return 1024
    return 220 if pid in BEHAVIOR_IDS else 512


def binding(row):
    # Include the original coded reference, settings, prompts, scoring, and effective limits.
    _require(row["provider"] in {"openai", "anthropic", "gemini"} and row["scoring"] == 2)
    return _digest(
        [
            "task-panel-2",
            row,
            FEATURES,
            REPEATS,
            [
                (t.probe_id, t.prompt, t.temperature, task_limit(row["provider"], t.probe_id))
                for t in TASKS
            ],
        ]
    )


def _positive(value):
    return type(value) is int and 0 < value <= 1_000_000


def _number(value, limit=1.5):
    return type(value) in (float, int) and 0 <= value <= limit and round(value, 4) == value


def _score(pid, text):
    if pid in BEHAVIOR_IDS:
        return {"pass": 1, "fail": 0, "unknown": None}[check_behavior(pid, text)]
    # Keep strict format penalties in the ordinary capability score. A
    # wrapper or footer alone must not create a stable routing vote.
    if pid == "adversarial_logic_trap":
        lines = text.strip().splitlines()
        if (
            len(lines) < 2
            or len(re.findall(r"FINAL_ANSWER\s*:", text, re.I)) != 1
            or not re.fullmatch(r"FINAL_ANSWER: -?(?:0|[1-9][0-9]*)", lines[-1].strip())
            or not any(ch.isalnum() for line in lines[:-1] for ch in line)
        ):
            return None
    elif _parse_strict_json_obj(text) is None:
        return None
    return evaluate_hard_probe(pid, text).score


def observe(pid, reply: LLMResponse):
    """Extract from the entire answer, before the engine saves a truncated excerpt."""
    _require(pid in BEHAVIOR_IDS or pid in HARD_IDS)
    if reason := exclusion_reason(reply):
        return {"excluded": reason}
    if not _positive(reply.prompt_tokens):
        return {"excluded": "missing_usage"}
    style = extract_stylometry_features({pid: reply.text})
    return {
        "tokens": reply.prompt_tokens,
        "score": _score(pid, reply.text),
        "style": [style[k] for k in FEATURES],
    }


def _distance(x, y):
    return math.dist(x, y) / math.sqrt(len(FEATURES))


class RoundSet:
    """Track replay risks locally. Only bounded numeric summaries leave this object."""

    def __init__(self):
        self._requests = set()
        self._seen = {}
        self._distinct = defaultdict(set)
        self._items = defaultdict(list)

    def add(self, pid, reply):
        item = observe(pid, reply)
        if reply.response_id:
            if reply.response_id in self._requests:
                raise ValueError("replayed_response_id")
            self._requests.add(reply.response_id)
        if "excluded" not in item:
            key = _digest("".join(reply.text.casefold().split()))
            self._distinct[pid].add(key)
            if self._seen.setdefault(key, pid) != pid:
                raise ValueError("cross_task_template")
        self._items[pid].append(item)
        return item

    def panel(self, row):
        inventory = {}
        for t in TASKS:
            pid = t.probe_id
            items = self._items[pid]
            _require(len(items) == REPEATS)
            missing = Counter(x["excluded"] for x in items if "excluded" in x)
            if missing:
                inventory[pid] = {"excluded": dict(missing)}
                continue
            if len({x["tokens"] for x in items}) != 1:
                inventory[pid] = {"excluded": {"meter_shift": REPEATS}}
                continue
            center = [
                round(fmean(vals), 4) for vals in zip(*(x["style"] for x in items), strict=True)
            ]
            radius = max(_distance(x["style"], center) for x in items)
            scores = [x["score"] for x in items]
            inventory[pid] = {
                "center": center,
                "radius": math.ceil(radius * 10000) / 10000,
                "tokens": items[0]["tokens"],
                "distinct": len(self._distinct[pid]),
                "scores": sorted(scores, key=lambda v: -1 if v is None else v),
            }
        panel = {"binding": binding(row), "tasks": inventory}
        validate_panel(row, panel)
        return panel


async def collect_panel(row, complete):
    """Use a caller-owned metered transport. Never retry, fill gaps or collect short answers here."""
    binding(row)
    rounds = RoundSet()
    for _ in range(REPEATS):
        for t in TASKS:
            reply = await complete(t)
            rounds.add(t.probe_id, reply)
    return rounds.panel(row)


def _valid_score(pid, value):
    if pid in BEHAVIOR_IDS:
        return value is None or (type(value) is int and value in (0, 1))
    return value is None or (_number(value, 1) and value in SCORES[pid])


def validate_panel(row, panel):
    _require(isinstance(panel, dict) and panel.keys() == {"binding", "tasks"})
    _require(panel["binding"] == binding(row))
    tasks = panel["tasks"]
    _require(isinstance(tasks, dict) and tasks.keys() == BEHAVIOR_IDS | HARD_IDS)
    for pid, item in tasks.items():
        _require(isinstance(item, dict))
        if item.keys() == {"excluded"}:
            errors = item["excluded"]
            _require(isinstance(errors, dict) and errors and errors.keys() <= EXCLUSIONS)
            _require(all(_positive(x) for x in errors.values()) and sum(errors.values()) <= REPEATS)
            _require("meter_shift" not in errors or errors == {"meter_shift": REPEATS})
            continue
        _require(item.keys() == {"tokens", "center", "radius", "distinct", "scores"})
        _require(_positive(item["tokens"]) and _number(item["radius"]))
        _require(_positive(item["distinct"]) and item["distinct"] <= REPEATS)
        center, scores = item["center"], item["scores"]
        _require(
            isinstance(center, list) and len(center) == len(FEATURES) and all(map(_number, center))
        )
        _require(isinstance(scores, list) and len(scores) == REPEATS)
        _require(all(_valid_score(pid, v) for v in scores))
        _require(scores == sorted(scores, key=lambda v: -1 if v is None else v))
        _require(len(set(scores)) <= item["distinct"])
    for ids, minimum in GROUPS.values():
        _require(sum(tasks[k].get("distinct", 0) >= 2 for k in ids) >= minimum)


def shared_ids(a, b, kind):
    return {
        pid
        for pid in GROUPS[kind][0]
        if "excluded" not in a["tasks"][pid] and "excluded" not in b["tasks"][pid]
    }


def usable_ids(a, b, kind):
    return {
        pid
        for pid in shared_ids(a, b, kind)
        if min(a["tasks"][pid]["distinct"], b["tasks"][pid]["distinct"]) > 1
    }


def _vote(x, left, right):
    """Give a task at most one vote. Conflicting measurements veto the group."""
    directions = set()
    a, b = left["scores"], right["scores"]
    # Stable scores only. Unknown is neither a failure nor a match.
    if (
        len(set(a)) == len(set(b)) == 1
        and None not in (a[0], b[0], x["score"])
        and abs(a[0] - b[0]) >= 0.5
    ):
        for side, values in (("matching", a), ("opposite", b)):
            if abs(x["score"] - values[0]) <= 0.1:
                directions.add(side)
    scored = "opposite" in directions
    gap = _distance(left["center"], right["center"])
    # Keep both clusters well separated even at their observed extremes.
    if gap >= 0.12 and 3 * (left["radius"] + right["radius"]) < gap:
        for side, ref in (("matching", left), ("opposite", right)):
            dist = _distance(x["style"], ref["center"])
            if dist <= max(0.04, 1.5 * ref["radius"]) and 3 * dist < gap:
                directions.add(side)
    if len(directions) > 1:
        return "conflict", False
    return next(iter(directions), "abstain"), scored


def compare_panel(kind, items, near, far):
    """Compare matched, completed questions. Never infer an ID or change a verdict."""
    result = dict(
        shared=0, matching=0, opposite=0, conflict=0, abstain=0, repeated=0, scored=0, clue=False
    )
    ids = shared_ids(near, far, kind)
    for pid in sorted(ids & items.keys()):
        x = items[pid]
        if "excluded" in x:
            continue
        a, b = near["tasks"][pid], far["tasks"][pid]
        if min(a["distinct"], b["distinct"]) == 1:
            result["repeated"] += 1
            continue
        result["shared"] += 1
        if kind == "hard" and (x["score"] is None or None in a["scores"] or None in b["scores"]):
            result["abstain"] += 1
            continue
        direction, scored = _vote(x, a, b)
        result[direction] += 1
        result["scored"] += int(scored)
    # The direction must survive removing any one question. Also require a
    # strict majority of comparable tasks, including those that abstained.
    result["clue"] = (
        result["shared"] >= GROUPS[kind][1]
        # Formatting can be rewritten across an entire batch. A single
        # check cannot corroborate a shared formatting change either.
        and result["scored"] >= 2
        and 2 * result["opposite"] > result["shared"]
        and not result["matching"]
        and not result["conflict"]
    )
    return result
