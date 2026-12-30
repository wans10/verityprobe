"""Offline cross-checks with development cases and exhaustive fair sign sequences."""

import json
import re
from collections import Counter
from itertools import product

from benchmarks import compact_tasks, confirm_tasks, paired_challenges
from verityprobe.blind_trial import BLIND, COMPARISONS, masked_tally, plan
from verityprobe.probes.reasoning_tasks import candidates
from verityprobe.probes.rule_pairs import KINDS, generate
from verityprobe.task_panel import TASKS


def printed_answer(prompt):
    words, data = prompt.split("\n")
    fields = data.split(" / ")
    if "WXYZ" in words:
        only = "只把" in words or "only the child's" in words
        values = list(map(int, fields[0]))
        stack = []
        for token in fields[1].split():
            if token == "[":
                stack.append(values.copy())
            elif token.startswith("]"):
                old = stack.pop()
                j = "WXYZ".index(token[1])
                if only:
                    old[j] = values[j]
                    values = old
                else:
                    values[j] = old[j]
            else:
                name, amount = token.split("+")
                values["WXYZ".index(name)] += int(amount)
        if stack:
            raise ValueError("unclosed scope")
        return "".join(str(i % 10) for i in values)
    if "->" in data:
        right = "从右到左" in words or "from right to left" in words
        orient = -1 if right else 1
        seq = fields[0][::orient]
        rules = {}
        for x in fields[1].split():
            a, b = x.split("->")
            rules[a[::orient]] = b[::orient]
        pattern = "|".join(rules)
        for _ in range(2):
            seq = re.sub(pattern, lambda m: rules[m[0]], seq)
        return seq[::orient]
    if len(fields) == 3:
        col = "先将第 c 列" in words or "rotate column" in words

        def coords(s):
            return [(int(r), int(c)) for r, c in re.findall(r"\((\d),(\d)\)", s)]

        lookup = {
            (r, c): value
            for r, line in enumerate(fields[0].split(), 1)
            for c, value in enumerate(line, 1)
        }
        if len(lookup) != 16 or len(coords(fields[1])) != 5:
            raise ValueError("malformed board")
        for r, c in coords(fields[1]):
            for vertical in (col, not col):
                updated = {}
                for (i, j), letter in lookup.items():
                    if vertical and j == c:
                        i = i % 4 + 1
                    elif not vertical and i == r:
                        j = j % 4 + 1
                    updated[i, j] = letter
                lookup = updated
        return "".join(lookup[cell] for cell in coords(fields[2]))
    if fields[1] != "1" or not ("只做一轮" in words or "exactly one round" in words):
        raise ValueError("unexpected ring revision")
    synchronous = "同时更新" in words or "simultaneously" in words
    xs = list(map(int, fields[0]))
    for _ in range(int(fields[1])):
        old = xs.copy()
        for i, x in enumerate(old):
            left, right = (
                (old if synchronous else xs)[i - 1],
                (old if synchronous else xs)[(i + 1) % len(old)],
            )
            xs[i] = (x + left + 2 * right) % 10
    return "".join(map(str, xs))


def historical_prompts():
    existing = {task.prompt for task in TASKS}
    existing.update(t.prompt for t in candidates())
    for family in ("claude", "gemini"):
        for module in (compact_tasks, confirm_tasks):
            existing.update(t.prompt for t in module.panel(family))
    for kind in ("grid", "ledger"):
        for phase in paired_challenges.PHASES:
            for task in paired_challenges.panel(kind, phase):
                existing.add(task.prompt)
                if task.copy_prompt:
                    existing.add(task.copy_prompt)
    return existing


def sign_check():
    """Fix the screen winner on the left. Enumerate signs conditional on non-ties."""
    rows = []
    for n in range(BLIND + 1):
        passed = 0
        for signs in product((True, False), repeat=n):
            votes = tuple((x, not x) for x in signs) + ((False, False),) * (BLIND - n)
            side = masked_tally(votes).direction(BLIND)
            flipped = masked_tally(tuple((b, a) for a, b in reversed(votes))).direction(BLIND)
            expected = None
            if n >= 8 and len(set(signs)) == 1:
                expected = int(not signs[0])
            if side != expected or flipped != (None if side is None else 1 - side):
                raise ValueError("sign test or side symmetry changed")
            passed += side == 0
        bound = len(COMPARISONS) * passed / 2**n
        if bound > plan()["familywise_alpha"]:
            raise ValueError("excess conditional family-wise bound")
        rows.append({"non_ties": n, "sequences": 2**n, "passed": passed, "union_bound": bound})
    return rows


def audit(per_kind=1000):
    if type(per_kind) is not int or per_kind < 2 or per_kind % 2:
        raise ValueError("need an even positive count")
    prior = historical_prompts()
    prompts, inputs = set(), set()
    practice = {generate(k, "practice", i).case_id for k in KINDS for i in (0, 1)}
    rows = {}
    for kind in KINDS:
        language, widths = Counter(), Counter()
        for i in range(per_kind):
            q = generate(kind, "offline-audit", i)
            data = q.prompts[0].splitlines()[1]
            if (
                q.case_id in practice
                or data in inputs
                or data != q.prompts[1].splitlines()[1]
                or sum(x != y for x, y in zip(*q.answers, strict=True)) < 2
            ):
                raise ValueError("duplicate, unpaired or weak contrast")
            inputs.add(data)
            language[q.language] += 1
            fields = data.split(" / ")
            original = fields[0]
            if kind == "tiles":
                original = "".join(
                    fields[0].split()[int(r) - 1][int(c) - 1]
                    for r, c in re.findall(r"\((\d),(\d)\)", fields[-1])
                )
            for arm, prompt in enumerate(q.prompts):
                answer = printed_answer(prompt)
                if (
                    prompt in prior
                    or prompt in prompts
                    or answer != q.answers[arm]
                    or answer == original
                    or answer in data
                    or q.grade(arm, answer) != "correct"
                    or q.grade(1 - arm, answer) != "opposite"
                ):
                    raise ValueError(f"rendered prompt check failed at {kind} {i} {arm}")
                prompts.add(prompt)
                widths[len(answer)] += 1
        if language != {"zh": per_kind // 2, "en": per_kind // 2}:
            raise ValueError("unbalanced panel")
        rows[kind] = {
            "pairs": per_kind,
            "languages": dict(language),
            "answer_lengths": dict(widths),
        }
    return {
        "development_only": True,
        "requests_sent": 0,
        "cases": len(inputs),
        "verified_prompts": len(prompts),
        "previous_prompts_checked": len(prior),
        "by_kind": rows,
        "sign_check": sign_check(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
