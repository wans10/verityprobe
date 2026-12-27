"""Deterministic tasks for the optional reasoning check and offline benchmarks."""

from __future__ import annotations

import heapq
import random
import re
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from verityprobe.models import LLMResponse

NAMES = ("schedule", "queue", "grid", "ledger")
VARIANTS = (0, 1, 2, 3)
EXPLICIT = (
    "\n请只输出最终等待时间总和。整条回复只能包含一行非负十进制整数，"
    "仅使用数字 0 到 9，除零本身外不得有前导零。不要输出单位、解释、标点或 Markdown。"
)
SUFFIX = "\n只回答一个非负十进制整数，不要单位或解释。"


@dataclass(frozen=True)
class Candidate:
    name: str
    variant: int
    prompt: str
    answer: int


def schedule(rng):
    jobs = []
    for start in rng.sample(range(19), 12):
        jobs.append((start, start + rng.randint(2, 6), rng.randint(1, 5), rng.randint(5, 25)))
    budget = 13
    prompt = (
        "下表每行是一个可选项目，四个整数依次为开始时刻、结束时刻、成本、收益。"
        "每个项目最多选择一次，选中就必须执行完整时段。一次只能执行一个项目，"
        "一个项目结束的时刻可以立刻开始另一个。总成本不超过13，最大总收益是多少？\n"
        + "\n".join(" ".join(map(str, job)) for job in jobs)
    )
    jobs.sort()
    starts = [job[0] for job in jobs]

    @lru_cache(None)
    def best(i, money):
        if i == len(jobs):
            return 0
        _, end, cost, value = jobs[i]
        skip = best(i + 1, money)
        if cost > money:
            return skip
        return max(skip, value + best(bisect_left(starts, end), money - cost))

    # Independent exhaustive subsets with pairwise interval checks.
    brute = 0
    for length in range(1, len(jobs) + 1):
        for selection in combinations(jobs, length):
            if sum(j[2] for j in selection) <= budget and all(
                x[1] <= y[0] for x, y in combinations(selection, 2)
            ):
                brute = max(brute, sum(j[3] for j in selection))
    return prompt, best(0, budget), brute


def queue(rng):
    jobs = [(rng.randrange(18), rng.randint(1, 5), rng.randint(1, 4)) for _ in range(11)]
    prompt = (
        "单台机器从时刻0开始可用。下表每行依次为编号、到达时刻、加工时长、优先级。"
        "机器空闲时立即从已到达的任务中选优先级数值最大的，同级选编号最小的。"
        "在任务结束时刻到达的任务也参加该次选择。没有任务可选就等待。"
        "任务开始后不得中断。求所有任务的等待时间之和，每个任务的等待时间为开始时刻减到达时刻。\n"
        + "\n".join(f"{i} {a} {d} {p}" for i, (a, d, p) in enumerate(jobs, 1))
    )
    pending = sorted((a, -p, i, d) for i, (a, d, p) in enumerate(jobs))
    ready = []
    time = total = 0
    while pending or ready:
        if not ready:
            time = max(time, pending[0][0])
        while pending and pending[0][0] <= time:
            a, priority, i, duration = pending.pop(0)
            heapq.heappush(ready, (priority, i, a, duration))
        _, _, a, duration = heapq.heappop(ready)
        total += time - a
        time += duration

    # Discrete simulation. Every queued job contributes one unit per waiting tick.
    left = set(range(len(jobs)))
    count = busy = tick = 0
    while left:
        available = [i for i in sorted(left) if jobs[i][0] <= tick]
        if available and busy == 0:
            chosen = max(available, key=lambda i: jobs[i][2])
            left.remove(chosen)
            busy = jobs[chosen][1]
            available.remove(chosen)
        count += len(available)
        busy = max(0, busy - 1)
        tick += 1
    return prompt, total, count


def grid(rng):
    blocked = set(rng.sample([(x, y) for x in range(1, 7) for y in range(1, 6)], 5))
    turns = rng.randint(4, 7)
    prompt = (
        "在整数格点上从 (0,0) 走到 (7,6)，每步只能将横坐标加1或将纵坐标加1。"
        f"禁止经过这些点 {sorted(blocked)}。"
        f"要求恰好转向 {turns} 次，第一步不算转向，相邻两步方向不同时计一次。共有多少条路径？"
    )

    @lru_cache(None)
    def paths(x, y, prev, remaining):
        if x > 7 or y > 6 or remaining < 0 or (x, y) in blocked:
            return 0
        if x == 7 and y == 6:
            return int(remaining == 0)
        return paths(x + 1, y, 1, remaining - (prev == 2)) + paths(
            x, y + 1, 2, remaining - (prev == 1)
        )

    count = 0
    for right in combinations(range(13), 7):
        steps = [i in right for i in range(13)]
        changes = sum(before != after for before, after in zip(steps[:-1], steps[1:], strict=True))
        if changes == turns:
            visited = {(sum(steps[:i]), i - sum(steps[:i])) for i in range(1, 14)}
            count += blocked.isdisjoint(visited)
    return prompt, paths(0, 0, 0, turns), count


def ledger(rng):
    records = [(i, v, rng.randint(5, 85)) for i in range(1, 10) for v in range(1, 3)]
    records.extend((i, 3, 0) for i in rng.sample(range(1, 10), 3))
    records.extend(rng.sample(records, 3))
    rng.shuffle(records)
    prompt = (
        "下面是乱序到达的订单记录，每行依次为订单号、版本号、金额（元）。"
        "每个订单只采用最大版本号的金额。完全相同的记录只计一次，"
        "若最高版本金额为0则整笔订单作废且不收运费。对每个有效订单分别打八五折并向下取整到元，"
        "再对每笔折后不足30元的有效订单加收4元运费。最终应收总金额是多少元？\n"
        + "\n".join(f"{i} {v} {a}" for i, v, a in records)
    )
    latest = {}
    for i, v, a in records:
        if i not in latest or latest[i][0] < v:
            latest[i] = v, a
    amounts = [a * 85 // 100 for _, a in latest.values() if a]
    result = sum(amounts) + 4 * sum(n < 30 for n in amounts)
    # Select unsuperseded rows independently, using exact integer ceiling for the discount.
    brute = 0
    for i, v, a in set(records):
        if not a or any(j == i and w > v for j, w, _ in records):
            continue
        net = a - (3 * a + 19) // 20
        brute += net + (4 if net < 30 else 0)
    return prompt, result, brute


def candidates(seed=20261225):
    for name, generate in zip(NAMES, (schedule, queue, grid, ledger), strict=True):
        for variant in VARIANTS:
            rng = random.Random(f"task-v1/{seed}/{name}/{variant}")
            prompt, first, second = generate(rng)
            if first != second or not 0 <= first <= 999999:
                raise ValueError("oracle_disagreement")
            yield Candidate(name, variant, prompt + SUFFIX, first)


def score(c: Candidate, r: LLMResponse):
    """Ignore malformed responses, including ambiguous answers and failed requests."""
    # A complete bare integer such as 429 may itself be the answer.
    if r.raw_error or r.truncated:
        return None
    text = r.text.strip()
    if not re.fullmatch(r"0|[1-9][0-9]{0,5}", text):
        return None
    return int(text) == c.answer
