"""Independent enumeration of paired truncation and answer-mapping controls."""

import json
from collections import Counter
from itertools import product

from verityprobe.models import LLMResponse
from verityprobe.probes import paired_format as lab


def audit():
    panel = lab.PANEL
    assert len({q.text for q in panel}) == len({q.key for q in panel}) == len(panel) == 64
    transitions = Counter()
    for start in range(0, 64, 4):
        block = panel[start : start + 4]
        assert len({(q.task, q.repeat, q.text.splitlines()[1]) for q in block}) == 1
        assert {q.cell for q in block} == set(range(4))
        transitions.update((a.cell, b.cell) for a, b in zip(block[:-1], block[1:], strict=True))
    assert len(transitions) == 12 and set(transitions.values()) == {4}
    assert Counter(q.cell for q in panel[::4]) == dict.fromkeys(range(4), 4)
    for j in range(4):
        assert Counter(q.cell for q in panel[j::4]) == dict.fromkeys(range(4), 4)
    for q in panel:
        menu = q.text.splitlines()[1].split(" | ")
        source = lab.TASKS[q.task][3].split()
        assert set(item[0] for item in menu) == set("ABCD")
        assert {item[2:] for item in menu} == set(source)
        for item in menu:
            code, option = item.split()
            expected = option.split("/")[0] if q.cell in (1, 3) else code
            for token in (code, option.split("/")[0]):
                state, index = lab.measure(q, LLMResponse(text=token, finish_reason="STOP"))
                if token == expected:
                    assert state == 1 and index == source.index(option)
                else:
                    assert state == 3 and index is None
    # Perturb one task and one repeat only, leave all other slots unsent.
    for row in product(range(5), repeat=4):
        summary = lab.summarize([row[q.cell] if q.task == q.repeat == 0 else 0 for q in panel])
        for field, offset in [("han_vs_letter", 1), ("zh_vs_en", 2)]:
            comparison = summary[field]
            pairs = [
                (x, row[i + offset])
                for i, x in enumerate(row)
                if not i & offset and 0 < x < 4 and 0 < row[i + offset] < 4
            ]
            differences = [int(y == 2) - int(x == 2) for x, y in pairs]
            assert comparison["paired"] == len(pairs)
            assert comparison["unpaired"] == 32 - len(pairs)
            assert comparison["right_only"] == differences.count(1)
            assert comparison["left_only"] == differences.count(-1)
            assert comparison["both"] == pairs.count((2, 2))
            assert comparison["neither"] == differences.count(0) - pairs.count((2, 2))
            assert comparison["right_minus_left"] == (
                sum(differences) / len(pairs) if pairs else None
            )
    for x, y, z, w in product((None, 0, 1, 2, 3), repeat=4):
        row = lab.repeat_counts(*[[pair[q.repeat] for q in panel] for pair in [(x, y), (z, w)]])
        complete = None not in (x, y, z, w)
        stable = complete and len({x, y}) == len({z, w}) == 1
        assert row == [[8 * complete, 8 * stable, 8 * (stable and x != z)]] * 4
    return dict(
        prompts=64,
        format_checks=512,
        transitions=len(transitions),
        status_patterns=625,
        choice_patterns=625,
    )


if __name__ == "__main__":
    print(json.dumps(audit()))
