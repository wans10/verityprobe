"""Offline controls for repeated task panels. No network or real model replies."""

import json
import random
from collections import Counter
from itertools import combinations

from verityprobe.library import BUNDLED
from verityprobe.models import LLMResponse
from verityprobe.providers import MOCK_PERSONAS
from verityprobe.task_panel import (
    BEHAVIOR_IDS,
    GROUPS,
    REPEATS,
    TASKS,
    RoundSet,
    compare_panel,
    observe,
)


def reply(pid, side, trial, *, natural=False, noise=0, template=False):
    """Two stylized formats, plus the project's two existing fixed mock personas."""
    if natural is True or (natural == "outcomes" and side):
        # Fixed mock answers, with small content changes for the three rounds.
        persona = MOCK_PERSONAS[
            ("sim-gpt-flagship", "sim-claude-flagship")[side if natural is True else 0]
        ]
        text = persona["styles" if pid in BEHAVIOR_IDS else "hard_responses"][pid]
        if pid == "multi_constraint_strict":
            data = json.loads(text)
            data["title"] = str(trial) + data["title"][1:]
            text = json.dumps(data, ensure_ascii=False)
        elif pid == "subtle_code_bug_audit":
            data = json.loads(text)
            data["explanations"][0] += f" ({trial})"
            text = json.dumps(data)
        elif pid == "adversarial_logic_trap":
            text = f"Step {trial}. " + text
        elif pid in BEHAVIOR_IDS:
            if pid == "code_func":
                text = text.replace("return ", f"# {trial}\n    return ", 1)
            else:
                text = f"({trial}) " + text
        # Leave the exact JSON needle answer deterministic, to test abstention.
    elif natural == "outcomes" and pid not in BEHAVIOR_IDS:
        # Wrong content with a parseable outer structure, not a format error.
        if pid == "adversarial_logic_trap":
            text = f"My calculation at step {trial} gives this result.\nFINAL_ANSWER: 54"
        elif pid == "multi_constraint_strict":
            text = json.dumps(
                {"title": f"item {trial}", "risk_level": "HIGH", "checksum": 99, "bullets": []}
            )
        elif pid == "subtle_code_bug_audit":
            text = json.dumps({"bugs": ["wrong"], "explanations": [f"unrelated {trial}"]})
        else:
            text = json.dumps({"codename": f"absent-{trial}", "net_rps": 900})
    else:
        # Deliberately identical answer content. A gateway changing the rendering
        # of the same reply is an indistinguishable negative control.
        parts = [f"Example {i} for {pid} in sample {trial}." for i in range(1, 6)]
        if side or template:
            text = "## Notes\n" + "\n".join(f"- **{p}**" for p in parts)
        else:
            text = " ".join(parts)
        text += " Extra detail." * noise
    return LLMResponse(
        text=text,
        prompt_tokens=100 + len(pid),
        completion_tokens=50,
        response_id=f"mock-{pid}-{trial}",
    )


def train(row, side, natural=False):
    rounds = RoundSet()
    for trial in range(REPEATS):
        for t in TASKS:
            pid = t.probe_id
            rounds.add(pid, reply(pid, side, trial, natural=natural))
    return rounds.panel(row)


def run(seed=1225, n=100):
    rows = json.loads(BUNDLED.read_bytes())["payload"]["profiles"]
    rng = random.Random(seed)
    results = {}
    for natural in (False, True, "outcomes"):
        a, b = (train(rows[i], i, natural) for i in range(2))
        for kind, (ids, _) in GROUPS.items():
            name = {False: "formats_", True: "fixed_mocks_", "outcomes": "outcomes_"}[
                natural
            ] + kind
            values = Counter()
            for m in range(len(ids) + 1):
                for changed in combinations(sorted(ids), m):
                    for side, near, far in [(0, a, b), (1, b, a)]:
                        items = {
                            pid: observe(
                                pid, reply(pid, side ^ (pid in changed), 4, natural=natural)
                            )
                            for pid in ids
                        }
                        result = compare_panel(kind, items, near, far)
                        values[f"n{m}"] += 1
                        values[f"clues{m}"] += int(result["clue"])
            results[name] = dict(values)
    a, b = (train(rows[i], i) for i in range(2))
    for kind, (ids, _) in GROUPS.items():
        for mode in ("extra_text", "clipped", "template", "random_format"):
            counts = Counter()
            for trial in range(n):
                items = {}
                for pid in sorted(ids):
                    change = mode == "template" or mode == "random_format" and rng.random() < 0.5
                    noise = rng.randrange(16) if mode == "extra_text" else 0
                    x = reply(pid, int(mode == "clipped"), 10 + trial, template=change, noise=noise)
                    if mode == "clipped" and pid not in sorted(ids)[:1]:
                        x.truncated = True
                    items[pid] = observe(pid, x)
                counts["n"] += 1
                counts["clues"] += int(compare_panel(kind, items, a, b)["clue"])
            results[mode + "_" + kind] = dict(counts)
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
